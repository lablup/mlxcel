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

//! Connect-time mutual challenge-response for the TCP transport core (#2637).
//!
//! Runs once per TCP connection, before any transport frame is read or
//! written, on both the accept side ([`server_handshake`]) and the connect
//! side ([`client_handshake`]). Both ends prove possession of the cluster
//! secret with HMAC-SHA256 over the full transcript, so a peer with the wrong
//! secret is rejected whichever side it is on. Wire shape, all big-endian and
//! length-prefixed:
//!
//! ```text
//! client -> server : MAGIC(8) | version u16 | suite u8 | nonce_c [32] | id_len u16 | identity
//! server -> client : MAGIC(8) | version u16 | suite u8 | nonce_s [32] | id_len u16 | identity
//!                    | tag_s = HMAC(K, "mlxcel-cluster-auth-v1/server", transcript)
//! client -> server : tag_c = HMAC(K, "mlxcel-cluster-auth-v1/client", transcript || tag_s)
//! server -> client : verdict u8 (0x01 accept; 0x02 at capacity, retry later;
//!                    anything else or EOF is a rejection)
//!                    | tag_v = HMAC(K, "mlxcel-cluster-auth-v1/verdict",
//!                                   transcript || tag_s || tag_c || verdict)
//! ```
//!
//! The verdict is authenticated (#2714): an on-path party can still drop
//! the connection, but it cannot turn an accept into an at-capacity verdict
//! (a healthy server reported as full, and backed off from) or a refusal
//! into an accept (a connection reported as up that fails on its first
//! send). A verdict record whose `tag_v` does not verify is a
//! [`HandshakeRejected`] on the client, which derives no keys from it.
//!
//! If the limit per source refused the client (#4386), the server appends that
//! limit to the at-capacity verdict, in the same write:
//!
//! ```text
//! server -> client : limit u32 | HMAC(K, "mlxcel-cluster-auth-v1/source-limit",
//!                                     transcript || tag_s || tag_c || verdict || limit)
//! ```
//!
//! A client that does not know this record has closed the connection by then, and
//! one that does takes its absence for the total limit, so `PROTOCOL_VERSION`
//! did not change.
//!
//! `identity` is the sender's listener address (`host:port`). The accept side
//! binds the client's identity to the TCP source IP
//! ([`bind_advertised_identity`]): an unspecified IP (`0.0.0.0`) is replaced
//! by the source IP, a concrete IP must equal it. The bound identity is what
//! the transport reports as the `from` of every frame on that connection,
//! which is what the pipeline runtime and the remote stage service authorize
//! against. The connect side does not bind the server's identity: it already
//! knows which address it dialed, the server's authenticator proves the peer
//! holds the secret, and a server reached through NAT or a port forward
//! legitimately advertises an address other than the one the client sees.
//!
//! `suite` names the per-frame protection suite
//! ([`super::frame_protection::FrameSuite`]) the sender will use after the
//! handshake. Both hellos are inside the authenticated transcript, so the
//! suite cannot be downgraded in transit; a server whose suite differs from
//! the client's answers with a rejection record instead of a hello.
//!
//! On success both sides hold the same two 32-byte nonces, and each derives
//! the connection's directional frame keys from them and the secret
//! ([`super::frame_protection::SessionKeys::derive`], HKDF-SHA256). The keys
//! are returned to the caller, which wraps the socket in a
//! [`super::tcp_frame::ProtectedStream`]; every frame after the handshake is
//! authenticated (and, with an AEAD suite, encrypted) under them (#2656).
//!
//! When the client's advertised identity is not its source IP, or its suite
//! is not this server's, the server answers with an explicit rejection record
//! instead of a server hello (#2655 item b):
//!
//! ```text
//! server -> client : REJECT_MAGIC(8) | reason u8 (0x01 identity not owned, 0x02 suite mismatch)
//! ```
//!
//! It still sends no nonce and no authenticator, so a client that lies about
//! its address never learns a valid server proof; the record only tells the
//! client what it can see for itself. The client turns it into a typed
//! [`HandshakeRejected`] so `Transport::connect` fails instead of warning.
//!
//! Failure classes the accept side distinguishes for the operator log:
//! [`PeerClosedBeforeHandshake`] (a liveness probe, debug only),
//! [`IdentityNotOwned`] (wrong bind or advertised address, or a NAT between
//! the nodes), [`ClientAbortedAfterServerProof`] (the client most likely holds
//! a different secret: it verified this server's authenticator, failed, and
//! closed), [`HandshakeRejected`] (a client authenticator that does not
//! verify although the server's own did, i.e. the transcript was altered),
//! and [`ConnectionLimitReached`] (the client authenticated but the listener
//! is at its connection cap, in total or for this source).
//!
//! Admission is part of the handshake (#2692): the accept side's `admit`
//! callback ([`server_handshake_admitting`]) runs only after the client's
//! authenticator verified, and a refusal from it is answered with the
//! `0x02` verdict, so the client gets a typed [`ServerAtCapacity`] (not
//! fatal: the pool retries it with backoff, see its docs) instead of an
//! accepted handshake followed by a closed socket, and a party without the
//! secret never learns the capacity state.
//!
//! Used by: tcp_transport (accept side), connection_pool (connect side),
//! stage_assignment (both sides). Both entry points take a bare `TcpStream`,
//! the cluster auth, the caller's own listener identity and the frame suite,
//! so any other TCP channel inside the cluster can reuse them as-is.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use super::cluster_auth::ClusterAuth;
use super::frame_protection::{FrameChannel, FrameSuite, HandshakeRole, SessionKeys};
use super::pending_handshakes::SlotRefusal;

const MAGIC: &[u8; 8] = b"MLXCAUTH";
/// Wire version of the handshake. 2 added the identity rejection record
/// (#2655); 3 added the frame suite byte and the derived per-frame keys
/// (#2656), so a build without frame protection fails with the explicit
/// version message; 4 added the at-capacity verdict (#2692); 5 appended the
/// verdict authenticator `tag_v` to the verdict byte (#2714), so a version-4
/// client would read a 1-byte verdict where a 33-byte record is sent. Mixed
/// versions are unsupported (discovery beacons and stage assignments already
/// pin `CARGO_PKG_VERSION`), so v0.10.0-beta.1 and v0.10.0-beta.2 cannot share a
/// cluster.
pub const PROTOCOL_VERSION: u16 = 5;
const NONCE_LEN: usize = 32;
const TAG_LEN: usize = 32;
const MAX_IDENTITY_LEN: usize = 255;
/// `MAGIC | version | suite | nonce | id_len`.
const HELLO_HEAD_LEN: usize = 8 + 2 + 1 + NONCE_LEN + 2;
const NONCE_OFFSET: usize = 8 + 2 + 1;
const SERVER_LABEL: &[u8] = b"mlxcel-cluster-auth-v1/server";
const CLIENT_LABEL: &[u8] = b"mlxcel-cluster-auth-v1/client";
/// Domain label of the verdict authenticator (#2714).
const VERDICT_LABEL: &[u8] = b"mlxcel-cluster-auth-v1/verdict";
/// Domain label of the limit that follows an at-capacity verdict (#4386).
const SOURCE_LIMIT_LABEL: &[u8] = b"mlxcel-cluster-auth-v1/source-limit";
/// `limit u32 | tag`.
const SOURCE_LIMIT_RECORD_LEN: usize = 4 + TAG_LEN;
/// How long the client waits for that record. It comes with the verdict, and a
/// server without one closes the connection instead.
const SOURCE_LIMIT_WAIT: Duration = Duration::from_secs(1);
/// `verdict u8 | tag_v`.
const VERDICT_RECORD_LEN: usize = 1 + TAG_LEN;
const VERDICT_ACCEPT: u8 = 0x01;
const VERDICT_REJECT: u8 = 0x00;
/// The client authenticated but the server is at its connection cap. Sent
/// only after the client's authenticator verified, so it tells nothing to a
/// party without the secret. Retryable on the client side.
const VERDICT_AT_CAPACITY: u8 = 0x02;

/// First 8 bytes of the server's reply when it refuses the client's advertised
/// identity or frame suite instead of sending a server hello. Followed by one
/// reason byte.
pub const REJECT_MAGIC: &[u8; 8] = b"MLXCREJ\0";
/// Reason byte: the advertised listener IP is not the TCP source IP.
pub const REJECT_IDENTITY_NOT_OWNED: u8 = 0x01;
/// Reason byte: the client's frame protection suite is not the server's.
pub const REJECT_FRAME_SUITE: u8 = 0x02;

/// Upper bound for the whole handshake on either side. A peer that connects
/// and then stalls holds one pending-handshake slot for at most this long.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// The peer completed enough of the protocol to be refused on authentication
/// grounds (a secret mismatch detected by this side, an altered transcript,
/// or an identity or suite refused by the server). Unlike an I/O error or a
/// timeout this is terminal: retrying the connection cannot fix it, so the
/// transport's pre-connect treats it as fatal instead of warning and
/// continuing.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct HandshakeRejected(pub String);

/// The peer connected and closed without sending a single byte. Liveness
/// probes (`probe_peers`, the router health monitor) do exactly this, so the
/// accept side logs it at debug rather than as a rejected handshake.
#[derive(Debug, thiserror::Error)]
#[error("peer closed the connection without starting the cluster handshake")]
pub struct PeerClosedBeforeHandshake;

/// Accept side: the client advertised a listener IP that is not the IP its
/// connection arrived from. The server answers with the rejection record and
/// sends no nonce or authenticator.
#[derive(Debug, thiserror::Error)]
#[error(
    "peer advertised identity {advertised} but connected from {source_ip}; refusing to bind a \
     listener address the peer does not own"
)]
pub struct IdentityNotOwned {
    pub advertised: String,
    pub source_ip: IpAddr,
}

/// Accept side: the client announced a frame protection suite other than
/// this server's. A configuration error on one side, never fixed by a retry.
#[derive(Debug, thiserror::Error)]
#[error(
    "peer uses frame protection suite id {peer_suite_id} but this node is configured for \
     {local} (id {}); every node of a cluster must use the same suite",
    local.wire_id()
)]
pub struct FrameSuiteMismatch {
    pub peer_suite_id: u8,
    pub local: FrameSuite,
}

/// Accept side: the server sent its authenticator and the client closed the
/// connection instead of answering with its own. A client that holds a
/// different secret does exactly this (it verifies the server's proof first,
/// fails, and hangs up), so this is reported as a probable secret mismatch.
#[derive(Debug, thiserror::Error)]
#[error(
    "client closed the connection after receiving this server's authenticator; it most likely \
     holds a different cluster secret"
)]
pub struct ClientAbortedAfterServerProof;

/// Connect side: the server verified this node's authenticator and then
/// answered with the at-capacity verdict. Unlike [`HandshakeRejected`] it is
/// not treated as fatal: the connection pool retries it with the same
/// backoff as a refused connect (#2712), so a peer that frees a slot within
/// the retry budget is reached by the same `acquire`, and returns it, still
/// in the error chain, only once the budget is spent; `Transport::connect`
/// then logs a warning and continues instead of failing as it does for a
/// rejection.
#[derive(Debug, thiserror::Error)]
#[error(
    "server authenticated this node but refused the connection: it already holds its maximum \
     {}; retry later",
    match .source_limit {
        Some(max) => format!("of {max} connections from this node's address"),
        None => "number of authenticated connections".to_string(),
    }
)]
pub struct ServerAtCapacity {
    /// The server's limit per source, if that is what refused this node. Nodes
    /// behind one address share it. `None` for the total limit, or if the server
    /// did not say (#4386).
    pub source_limit: Option<u32>,
}

/// Accept side: the client authenticated, but the caller's `admit` callback
/// ([`server_handshake_admitting`]) found no free connection slot. The client
/// was told so with the at-capacity verdict.
#[derive(Debug, thiserror::Error)]
#[error(
    "authenticated peer {peer} refused: this node already holds its maximum number of \
     authenticated connections: {refusal}"
)]
pub struct ConnectionLimitReached {
    /// The client's bound listener identity.
    pub peer: String,
    /// The limit that refused it.
    pub(crate) refusal: SlotRefusal,
}

/// Bind an advertised listener identity to the TCP source IP it arrived from.
///
/// Returns the identity the transport should report for the connection. A
/// concrete advertised IP that differs from the source IP is an
/// [`IdentityNotOwned`] error.
pub fn bind_advertised_identity(advertised: &str, source_ip: IpAddr) -> Result<String> {
    let advertised_addr: SocketAddr = advertised.parse().with_context(|| {
        // Debug formatting escapes control characters: the identity is
        // unauthenticated peer input and ends up in the operator log.
        format!("peer advertised identity {advertised:?} is not a socket address")
    })?;
    let source_ip = source_ip.to_canonical();
    let advertised_ip = advertised_addr.ip().to_canonical();
    if advertised_ip.is_unspecified() {
        return Ok(SocketAddr::new(source_ip, advertised_addr.port()).to_string());
    }
    if advertised_ip != source_ip {
        return Err(IdentityNotOwned {
            advertised: advertised.to_string(),
            source_ip,
        }
        .into());
    }
    Ok(SocketAddr::new(advertised_ip, advertised_addr.port()).to_string())
}

fn encode_hello(nonce: &[u8; NONCE_LEN], identity: &str, suite: FrameSuite) -> Result<Vec<u8>> {
    let id = identity.as_bytes();
    if id.len() > MAX_IDENTITY_LEN {
        bail!(
            "local transport identity '{identity}' exceeds {MAX_IDENTITY_LEN} bytes; use a \
             numeric host:port bind address"
        );
    }
    let mut buf = Vec::with_capacity(HELLO_HEAD_LEN + id.len());
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&PROTOCOL_VERSION.to_be_bytes());
    buf.push(suite.wire_id());
    buf.extend_from_slice(nonce);
    buf.extend_from_slice(&(id.len() as u16).to_be_bytes());
    buf.extend_from_slice(id);
    Ok(buf)
}

/// Which end sent the hello being read. Only a hello from the server may be
/// replaced by the identity rejection record.
#[derive(Clone, Copy)]
enum HelloFrom<'a> {
    /// The connect side reading the server's hello; `local_identity` is the
    /// identity this client advertised, named in the rejection message.
    Server { local_identity: &'a str },
    /// The accept side reading the client's hello.
    Client,
}

impl HelloFrom<'_> {
    fn role(self) -> &'static str {
        match self {
            Self::Server { .. } => "server",
            Self::Client => "client",
        }
    }
}

/// One parsed hello: its exact bytes (for the transcript) and its fields.
struct Hello {
    raw: Vec<u8>,
    identity: String,
    nonce: [u8; NONCE_LEN],
    suite_id: u8,
}

/// Read one hello (without any trailing tag).
///
/// The first 8 bytes are read before the rest so the connect side can tell a
/// rejection record from a hello; 0 bytes is still
/// [`PeerClosedBeforeHandshake`].
async fn read_hello(stream: &mut TcpStream, from: HelloFrom<'_>) -> Result<Hello> {
    let role = from.role();
    let mut head = [0u8; HELLO_HEAD_LEN];
    let first = stream
        .read(&mut head[..8])
        .await
        .with_context(|| format!("{role} connection failed before the cluster handshake"))?;
    if first == 0 {
        return Err(PeerClosedBeforeHandshake.into());
    }
    stream
        .read_exact(&mut head[first..8])
        .await
        .with_context(|| {
            format!("{role} closed the connection before completing the cluster handshake")
        })?;
    if let HelloFrom::Server { local_identity } = from
        && &head[..8] == REJECT_MAGIC
    {
        return Err(read_rejection_reason(stream, local_identity).await.into());
    }
    if &head[..8] != MAGIC {
        bail!(
            "{role} did not start the cluster handshake (unexpected bytes); the peer is either \
             not an mlxcel cluster transport or runs a build without cluster authentication"
        );
    }
    stream.read_exact(&mut head[8..]).await.with_context(|| {
        format!("{role} closed the connection before completing the cluster handshake")
    })?;
    let version = u16::from_be_bytes([head[8], head[9]]);
    if version != PROTOCOL_VERSION {
        bail!(
            "{role} speaks cluster handshake version {version}, this build expects \
             {PROTOCOL_VERSION}"
        );
    }
    let suite_id = head[10];
    let mut nonce = [0u8; NONCE_LEN];
    nonce.copy_from_slice(&head[NONCE_OFFSET..NONCE_OFFSET + NONCE_LEN]);
    let id_len = u16::from_be_bytes([head[HELLO_HEAD_LEN - 2], head[HELLO_HEAD_LEN - 1]]) as usize;
    if id_len > MAX_IDENTITY_LEN {
        bail!("{role} advertised an identity longer than {MAX_IDENTITY_LEN} bytes");
    }
    let mut id = vec![0u8; id_len];
    stream
        .read_exact(&mut id)
        .await
        .with_context(|| format!("{role} truncated its cluster handshake identity"))?;
    let identity = String::from_utf8(id.clone())
        .with_context(|| format!("{role} advertised a non-UTF-8 identity"))?;
    let mut raw = head.to_vec();
    raw.extend_from_slice(&id);
    Ok(Hello {
        raw,
        identity,
        nonce,
        suite_id,
    })
}

/// Connect side: the server answered with the rejection record. Read the
/// reason byte and describe it. A truncated record is still a rejection.
async fn read_rejection_reason(stream: &mut TcpStream, local_identity: &str) -> HandshakeRejected {
    let mut reason = [0u8; 1];
    let reason = match stream.read_exact(&mut reason).await {
        Ok(_) => Some(reason[0]),
        Err(_) => None,
    };
    match reason {
        Some(REJECT_IDENTITY_NOT_OWNED) | None => HandshakeRejected(format!(
            "server refused this node's advertised identity {local_identity}: the advertised IP \
             must be the address the server sees this connection come from (check the bind or \
             advertised address and any NAT or port forward between the nodes)"
        )),
        Some(REJECT_FRAME_SUITE) => HandshakeRejected(
            "server refused this node's frame protection suite: every node of a cluster must be \
             configured for the same suite"
                .to_string(),
        ),
        Some(code) => HandshakeRejected(format!(
            "server refused this node's cluster handshake with reason code {code:#04x}"
        )),
    }
}

async fn read_tag(stream: &mut TcpStream, what: &str) -> Result<[u8; TAG_LEN]> {
    let mut tag = [0u8; TAG_LEN];
    stream
        .read_exact(&mut tag)
        .await
        .with_context(|| format!("connection closed before the {what} authenticator arrived"))?;
    Ok(tag)
}

/// Accept side: send `verdict || tag_v`, with `tag_v` signed over
/// `transcript` (`client_hello || server_hello || tag_s || tag_c`) extended
/// with the verdict byte, so the client can tell the server's decision from
/// an on-path edit of it (#2714). Used to accept, and to reject after a failed
/// client authenticator; [`write_at_capacity`] sends the third verdict.
async fn write_verdict(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    transcript: &[u8],
    verdict: u8,
) -> std::io::Result<()> {
    let mut record = Vec::with_capacity(VERDICT_RECORD_LEN);
    record.push(verdict);
    record.extend_from_slice(&auth.sign(VERDICT_LABEL, &verdict_message(transcript, verdict)));
    stream.write_all(&record).await?;
    stream.flush().await
}

/// The bytes `tag_v` authenticates: the full transcript through `tag_c`,
/// then the verdict byte.
fn verdict_message(transcript: &[u8], verdict: u8) -> Vec<u8> {
    let mut message = Vec::with_capacity(transcript.len() + 1);
    message.extend_from_slice(transcript);
    message.push(verdict);
    message
}

/// Accept side: send the at-capacity verdict, followed by the limit if `refusal`
/// is about the client's own source.
async fn write_at_capacity(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    transcript: &[u8],
    refusal: SlotRefusal,
) -> std::io::Result<()> {
    let mut message = verdict_message(transcript, VERDICT_AT_CAPACITY);
    let mut record = vec![VERDICT_AT_CAPACITY];
    record.extend_from_slice(&auth.sign(VERDICT_LABEL, &message));
    if let SlotRefusal::PerIp { max, .. } = refusal {
        let limit = u32::try_from(max).unwrap_or(u32::MAX).to_be_bytes();
        message.extend_from_slice(&limit);
        record.extend_from_slice(&limit);
        record.extend_from_slice(&auth.sign(SOURCE_LIMIT_LABEL, &message));
    }
    stream.write_all(&record).await?;
    stream.flush().await
}

/// Connect side: the limit per source that follows an at-capacity verdict, if
/// one does. It only explains the verdict, which is authenticated by itself, so
/// a record that is missing or does not verify is no error.
async fn read_source_limit(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    transcript: &[u8],
) -> Option<u32> {
    let mut record = [0u8; SOURCE_LIMIT_RECORD_LEN];
    let read = stream.read_exact(&mut record);
    tokio::time::timeout(SOURCE_LIMIT_WAIT, read)
        .await
        .ok()?
        .ok()?;
    let (limit, tag) = record.split_at(4);
    let mut message = verdict_message(transcript, VERDICT_AT_CAPACITY);
    message.extend_from_slice(limit);
    auth.verify(SOURCE_LIMIT_LABEL, &message, tag)
        .then(|| limit.try_into().ok().map(u32::from_be_bytes))
        .flatten()
}

async fn write_rejection(stream: &mut TcpStream, reason: u8) {
    let _ = stream
        .write_all(&[REJECT_MAGIC.as_slice(), &[reason]].concat())
        .await;
    let _ = stream.flush().await;
}

/// Connect side. Proves possession of the secret to the server and verifies
/// the server's proof (mutual authentication). Returns the per-connection
/// frame keys for `suite`, which the caller must use for every frame on this
/// connection.
pub async fn client_handshake(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    local_identity: &str,
    suite: FrameSuite,
) -> Result<SessionKeys> {
    client_handshake_on(stream, auth, local_identity, suite, FrameChannel::Transport).await
}

/// [`client_handshake`] for a named [`FrameChannel`]: the returned frame keys
/// are bound to `channel`, so both ends must name the same one.
pub async fn client_handshake_on(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    local_identity: &str,
    suite: FrameSuite,
    channel: FrameChannel,
) -> Result<SessionKeys> {
    tokio::time::timeout(
        HANDSHAKE_TIMEOUT,
        client_handshake_inner(stream, auth, local_identity, suite, channel),
    )
    .await
    .map_err(|_| anyhow::anyhow!("cluster handshake timed out after {HANDSHAKE_TIMEOUT:?}"))?
}

async fn client_handshake_inner(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    local_identity: &str,
    suite: FrameSuite,
    channel: FrameChannel,
) -> Result<SessionKeys> {
    let client_nonce = auth.random_nonce();
    let client_hello = encode_hello(&client_nonce, local_identity, suite)?;
    stream.write_all(&client_hello).await?;
    stream.flush().await?;

    let server_hello = read_hello(stream, HelloFrom::Server { local_identity }).await?;
    let tag_s = read_tag(stream, "server").await?;
    let mut transcript = client_hello;
    transcript.extend_from_slice(&server_hello.raw);
    if !auth.verify(SERVER_LABEL, &transcript, &tag_s) {
        return Err(HandshakeRejected(
            "server failed the cluster handshake: its authenticator does not verify under the \
             configured cluster secret (secret mismatch)"
                .to_string(),
        )
        .into());
    }
    // The server echoes the suite it will use; it refused ours otherwise.
    if server_hello.suite_id != suite.wire_id() {
        return Err(HandshakeRejected(format!(
            "server announced frame protection suite id {} but this node is configured for \
             {suite}; every node of a cluster must use the same suite",
            server_hello.suite_id
        ))
        .into());
    }
    transcript.extend_from_slice(&tag_s);
    let tag_c = auth.sign(CLIENT_LABEL, &transcript);
    stream.write_all(&tag_c).await?;
    stream.flush().await?;
    transcript.extend_from_slice(&tag_c);

    let mut record = [0u8; VERDICT_RECORD_LEN];
    stream
        .read_exact(&mut record)
        .await
        .context("server closed the connection instead of accepting the cluster handshake")?;
    let (verdict, tag_v) = record.split_at(1);
    let verdict = verdict[0];
    // Verify before branching on the verdict: an unauthenticated verdict
    // byte would let an on-path party choose how this failure is reported,
    // or report a refused connection as up (#2714).
    if !auth.verify(VERDICT_LABEL, &verdict_message(&transcript, verdict), tag_v) {
        return Err(HandshakeRejected(
            "server's handshake verdict does not verify under the cluster secret; the verdict \
             was altered in transit"
                .to_string(),
        )
        .into());
    }
    match verdict {
        VERDICT_ACCEPT => {}
        VERDICT_AT_CAPACITY => {
            let source_limit = read_source_limit(stream, auth, &transcript).await;
            return Err(ServerAtCapacity { source_limit }.into());
        }
        _ => {
            return Err(HandshakeRejected(
                "server rejected this node's authenticator although the server's own \
                 authenticator verified; the handshake was altered in transit"
                    .to_string(),
            )
            .into());
        }
    }
    Ok(SessionKeys::derive(
        auth,
        channel,
        suite,
        &client_nonce,
        &server_hello.nonce,
        HandshakeRole::Client,
    ))
}

/// Accept side. Verifies the client's proof and proves possession of the
/// secret back. Returns the client's bound identity, which the transport
/// reports as the `from` of every frame on this connection, and the
/// per-connection frame keys.
///
/// Writes the rejection record itself when the client's advertised identity
/// is not its source IP or its suite is not `suite`, so every caller (not only
/// `TcpTransport`) gets that behavior.
pub async fn server_handshake(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    local_identity: &str,
    suite: FrameSuite,
) -> Result<(String, SessionKeys)> {
    server_handshake_on(stream, auth, local_identity, suite, FrameChannel::Transport).await
}

/// [`server_handshake`] for a named [`FrameChannel`]: the returned frame keys
/// are bound to `channel`, so both ends must name the same one.
pub async fn server_handshake_on(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    local_identity: &str,
    suite: FrameSuite,
    channel: FrameChannel,
) -> Result<(String, SessionKeys)> {
    server_handshake_admitting(stream, auth, local_identity, suite, channel, || Ok(()))
        .await
        .map(|(identity, keys, ())| (identity, keys))
}

/// [`server_handshake_on`] with admission inside the handshake (#2692).
///
/// `admit` is called exactly once, and only after the client's authenticator
/// verified, so a party without the secret never learns whether this node has
/// a free slot. `Ok(permit)` accepts the connection and the permit is
/// returned with the identity and keys; a refusal answers the client with the
/// at-capacity verdict (the client fails with [`ServerAtCapacity`]) and fails
/// here with [`ConnectionLimitReached`]. A listener that admits everything
/// passes `|| Ok(())`.
pub(crate) async fn server_handshake_admitting<P>(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    local_identity: &str,
    suite: FrameSuite,
    channel: FrameChannel,
    admit: impl FnOnce() -> Result<P, SlotRefusal>,
) -> Result<(String, SessionKeys, P)> {
    tokio::time::timeout(
        HANDSHAKE_TIMEOUT,
        server_handshake_inner(stream, auth, local_identity, suite, channel, admit),
    )
    .await
    .map_err(|_| anyhow::anyhow!("cluster handshake timed out after {HANDSHAKE_TIMEOUT:?}"))?
}

async fn server_handshake_inner<P>(
    stream: &mut TcpStream,
    auth: &ClusterAuth,
    local_identity: &str,
    suite: FrameSuite,
    channel: FrameChannel,
    admit: impl FnOnce() -> Result<P, SlotRefusal>,
) -> Result<(String, SessionKeys, P)> {
    let client_hello = read_hello(stream, HelloFrom::Client).await?;
    let source_ip = stream.peer_addr().context("peer address")?.ip();
    // Bind before replying so a client that lies about its address never
    // learns a valid server authenticator: it gets the rejection record and
    // nothing else (no nonce, no proof). Only a well-formed identity naming
    // another IP gets the record; an identity that is not a socket address
    // at all comes from no mlxcel client (each advertises its listener
    // `SocketAddr`), so it is a protocol error and the connection is closed
    // without a reply, like any other malformed hello.
    let bound = match bind_advertised_identity(&client_hello.identity, source_ip) {
        Ok(bound) => bound,
        Err(err) => {
            if err.downcast_ref::<IdentityNotOwned>().is_some() {
                write_rejection(stream, REJECT_IDENTITY_NOT_OWNED).await;
            }
            return Err(err);
        }
    };
    if client_hello.suite_id != suite.wire_id() {
        write_rejection(stream, REJECT_FRAME_SUITE).await;
        return Err(FrameSuiteMismatch {
            peer_suite_id: client_hello.suite_id,
            local: suite,
        }
        .into());
    }

    let server_nonce = auth.random_nonce();
    let server_hello = encode_hello(&server_nonce, local_identity, suite)?;
    let mut transcript = client_hello.raw;
    transcript.extend_from_slice(&server_hello);
    let tag_s = auth.sign(SERVER_LABEL, &transcript);
    let mut reply = server_hello;
    reply.extend_from_slice(&tag_s);
    stream.write_all(&reply).await?;
    stream.flush().await?;

    let tag_c = match read_tag(stream, "client").await {
        Ok(tag) => tag,
        Err(err) if is_peer_abort(&err) => return Err(ClientAbortedAfterServerProof.into()),
        Err(err) => return Err(err),
    };
    transcript.extend_from_slice(&tag_s);
    let client_verified = auth.verify(CLIENT_LABEL, &transcript, &tag_c);
    // Every verdict is signed over the transcript through tag_c, whichever
    // tag the client sent, so the record binds the decision to this
    // exchange (#2714).
    transcript.extend_from_slice(&tag_c);
    if !client_verified {
        let _ = write_verdict(stream, auth, &transcript, VERDICT_REJECT).await;
        return Err(HandshakeRejected(
            "client failed the cluster handshake: its authenticator does not verify under the \
             configured cluster secret (secret mismatch)"
                .to_string(),
        )
        .into());
    }
    // Admission comes after authentication: only a holder of the secret
    // learns whether this node is at its connection cap, and it learns it
    // as a typed verdict instead of an accept followed by a closed socket.
    let permit = match admit() {
        Ok(permit) => permit,
        Err(refusal) => {
            let _ = write_at_capacity(stream, auth, &transcript, refusal).await;
            let peer = bound;
            return Err(ConnectionLimitReached { peer, refusal }.into());
        }
    };
    write_verdict(stream, auth, &transcript, VERDICT_ACCEPT).await?;
    let keys = SessionKeys::derive(
        auth,
        channel,
        suite,
        &client_hello.nonce,
        &server_nonce,
        HandshakeRole::Server,
    );
    Ok((bound, keys, permit))
}

/// Whether an I/O error (possibly wrapped in context) is the peer ending the
/// stream mid-read: an orderly close (`UnexpectedEof`) or an abortive one (a
/// reset, for example a client that closes with unread data or with
/// `SO_LINGER` 0). Both mean the client gave up on the handshake.
fn is_peer_abort(err: &anyhow::Error) -> bool {
    use std::io::ErrorKind;
    err.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|io| {
            matches!(
                io.kind(),
                ErrorKind::UnexpectedEof
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::BrokenPipe
            )
        })
    })
}

#[cfg(test)]
#[path = "cluster_handshake_tests.rs"]
mod tests;
