// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A single disposable registration per worker. Only the descriptor crosses
//! the authenticated control connection. UCX itself requires a trusted host.
use crate::distributed::{FrameSuite, tcp_transport::TcpTransportConfig};
use anyhow::{Context, Result, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::{net::SocketAddr, path::PathBuf, process::Stdio};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
};

pub(super) const LIMIT: u64 = 64 << 20;
const MAX_DESCRIPTOR: usize = 8192;
const HELPER: &str = include_str!("../../../scripts/nixl_handoff.py");

// One qualified profile, not a claim of device-memory or RDMA support.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub(super) enum Profile {
    #[serde(rename = "nixl-cu13/1.6.0/ucx-1.23.0/tcp-lo/dram/read/v1")]
    Host,
}

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Policy {
    #[default]
    Tcp,
    Prefer,
    Required,
}

pub(super) fn local(peer: &str) -> bool {
    peer.parse::<SocketAddr>()
        .is_ok_and(|addr| addr.ip().is_loopback())
}

fn python() -> Result<PathBuf> {
    let path =
        PathBuf::from(std::env::var_os("MLXCEL_NIXL_PYTHON").context("set MLXCEL_NIXL_PYTHON")?);
    ensure!(
        path.is_absolute() && path.is_file(),
        "expected absolute NIXL Python executable"
    );
    Ok(path)
}

impl Policy {
    pub fn configured(bind: &TcpTransportConfig) -> Result<Self> {
        let policy = match std::env::var("MLXCEL_HANDOFF_PROVIDER") {
            Err(std::env::VarError::NotPresent) => return Ok(Self::Tcp),
            Ok(v) if v == "tcp" => return Ok(Self::Tcp),
            Ok(v) if v == "prefer-nixl" => Self::Prefer,
            Ok(v) if v == "nixl" => Self::Required,
            _ => anyhow::bail!("expected tcp, prefer-nixl or nixl"),
        };
        ensure!(
            local(&bind.bind_address)
                && bind.auth.is_some()
                && bind.frame_suite != FrameSuite::HmacSha256,
            "NIXL requires trusted loopback and encrypted authenticated control"
        );
        python()?;
        Ok(policy)
    }

    pub fn accepts(self, peer: &str, size: u64) -> bool {
        self != Self::Tcp && local(peer) && (1..=LIMIT).contains(&size)
    }
}

fn spawn(role: &str, size: u64) -> Result<Child> {
    ensure!(
        (1..=LIMIT).contains(&size),
        "invalid NIXL registration size"
    );
    Ok(Command::new(python()?)
        .env_clear()
        .env("MLXCEL_NIXL_PARENT", std::process::id().to_string())
        .env("PATH", "/usr/bin:/bin")
        .args(["-I", "-c", HELPER, role, &size.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?)
}

pub(super) struct Source(Child);

impl Source {
    pub fn new(size: u64) -> Result<Self> {
        Ok(Self(spawn("source", size)?))
    }

    pub async fn register(&mut self, bytes: &[u8]) -> Result<String> {
        let child = &mut self.0;
        child
            .stdin
            .as_mut()
            .context("source stdin")?
            .write_all(bytes)
            .await?;
        let out = child.stdout.as_mut().context("source stdout")?;
        let n = out.read_u32().await? as usize;
        ensure!(
            (17..=MAX_DESCRIPTOR).contains(&n),
            "invalid NIXL descriptor"
        );
        let mut desc = vec![0; n];
        out.read_exact(&mut desc).await?;
        Ok(STANDARD.encode(desc))
    }

    // Called only after the matching import ACK. A cleanup error cannot
    // undo an already committed decode or trigger a second transfer.
    async fn release(&mut self) -> Result<()> {
        self.0
            .stdin
            .take()
            .context("source stdin")?
            .write_all(b"A")
            .await?;
        ensure!(self.0.wait().await?.success(), "NIXL source cleanup failed");
        Ok(())
    }

    // The prefill loop is serial. Don't start the next registration until
    // this one has exited, even on a failed grant exchange or a stuck ACK.
    pub async fn finish(mut self, imported: bool) -> Result<()> {
        if !imported {
            return terminate(&mut self.0).await;
        }
        let result = tokio::time::timeout(std::time::Duration::from_secs(3), self.release())
            .await
            .map_err(anyhow::Error::from)
            .and_then(|r| r);
        if result.is_err() {
            terminate(&mut self.0).await?;
        }
        result
    }
}

async fn terminate(child: &mut Child) -> Result<()> {
    let _ = child.start_kill();
    child.wait().await.context("reap NIXL helper")?;
    Ok(())
}

pub(super) async fn read(
    size: u64,
    descriptor: String,
    deadline: tokio::time::Instant,
) -> Result<Bytes> {
    let desc = STANDARD.decode(descriptor)?;
    ensure!(
        (17..=MAX_DESCRIPTOR).contains(&desc.len()),
        "invalid NIXL descriptor"
    );
    ensure!(tokio::time::Instant::now() < deadline, "expired NIXL read");
    receive(spawn("read", size)?, size, &desc, deadline).await
}

// A dropped Child only requests a kill. Keep the pending read charged until
// the OS has reaped the helper, including on timeout and short output.
async fn receive(
    mut child: Child,
    size: u64,
    desc: &[u8],
    deadline: tokio::time::Instant,
) -> Result<Bytes> {
    let result = tokio::time::timeout_at(deadline, exchange(&mut child, size, desc))
        .await
        .map_err(anyhow::Error::from)
        .and_then(|r| r);
    if result.is_err() {
        terminate(&mut child).await?;
    }
    result
}

async fn exchange(child: &mut Child, size: u64, desc: &[u8]) -> Result<Bytes> {
    let mut input = child.stdin.take().context("reader stdin")?;
    input.write_u32(desc.len() as u32).await?;
    input.write_all(desc).await?;
    drop(input);
    let mut data = vec![0; size as usize];
    let mut output = child.stdout.take().context("reader stdout")?;
    output.read_exact(&mut data).await?;
    ensure!(
        output.read(&mut [0]).await? == 0 && child.wait().await?.success(),
        "NIXL read failed"
    );
    Ok(data.into())
}

#[cfg(all(test, target_os = "linux"))]
fn blocked_helper() -> Child {
    Command::new("/bin/sleep")
        .arg("60")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap()
}

#[cfg(all(test, target_os = "linux"))]
#[tokio::test]
async fn cancelled_source_is_reaped_before_next_registration() {
    let child = blocked_helper();
    let pid = child.id().unwrap();
    Source(child).finish(false).await.unwrap();
    assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
}

#[cfg(all(test, target_os = "linux"))]
#[tokio::test]
async fn timed_out_reader_is_reaped_before_returning_capacity() {
    let child = blocked_helper();
    let pid = child.id().unwrap();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(50);
    let err = receive(child, 1, &[0; 17], deadline).await.unwrap_err();
    assert!(err.is::<tokio::time::error::Elapsed>());
    assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
}
