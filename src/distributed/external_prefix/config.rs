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

//! Operator configuration of the external prefix tier (issue #3699) and the
//! CLI flags that produce it. The tier is off unless a directory is given.

use std::path::PathBuf;
use std::time::Duration;

/// Resolved configuration. Present only when the operator enabled the tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalPrefixConfig {
    /// Use a local Mooncake Store bridge instead of files.
    pub mooncake: bool,
    /// Private directory of the filesystem tier or bridge.
    pub dir: PathBuf,
    /// Deployment namespace bound into every chunk key.
    pub namespace: String,
    /// Tokens per published chunk; a multiple of the pool block size.
    pub chunk_tokens: usize,
    /// Bytes the directory may hold.
    pub quota_bytes: u64,
    /// A chunk not looked up for this long expires.
    pub ttl: Duration,
    /// Host bytes read and write staging may hold at once.
    pub staging_bytes: usize,
    /// How long an admitted request waits for a restore before it prefills
    /// from its local boundary.
    pub restore_timeout: Duration,
    /// Restores in flight at once; further requests skip the tier.
    pub max_pending_reads: usize,
    /// Queued publications; further ones are dropped.
    pub max_pending_writes: usize,
    /// Operator-supplied immutable weights revision (for example a hub
    /// commit hash). When absent the revision is the SHA-256 of the weight
    /// files, computed once at startup.
    pub weights_revision: Option<String>,
}

impl ExternalPrefixConfig {
    pub const DEFAULT_NAMESPACE: &'static str = "default";
    pub const DEFAULT_CHUNK_TOKENS: usize = 256;
    pub const DEFAULT_QUOTA_BYTES: u64 = 4 << 30;
    pub const DEFAULT_TTL_SECONDS: u64 = 24 * 3600;
    pub const DEFAULT_STAGING_BYTES: usize = 256 << 20;
    pub const DEFAULT_RESTORE_TIMEOUT_MS: u64 = 1000;
    pub const DEFAULT_MAX_PENDING_READS: usize = 8;
    pub const DEFAULT_MAX_PENDING_WRITES: usize = 16;

    /// A configuration with every bound at its default.
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            mooncake: false,
            namespace: Self::DEFAULT_NAMESPACE.to_string(),
            chunk_tokens: Self::DEFAULT_CHUNK_TOKENS,
            quota_bytes: Self::DEFAULT_QUOTA_BYTES,
            ttl: Duration::from_secs(Self::DEFAULT_TTL_SECONDS),
            staging_bytes: Self::DEFAULT_STAGING_BYTES,
            restore_timeout: Duration::from_millis(Self::DEFAULT_RESTORE_TIMEOUT_MS),
            max_pending_reads: Self::DEFAULT_MAX_PENDING_READS,
            max_pending_writes: Self::DEFAULT_MAX_PENDING_WRITES,
            weights_revision: None,
        }
    }
}

/// `--external-prefix-*` flags, flattened into both server command lines.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct ExternalPrefixArgs {
    /// Enable the external prefix KV tier (ADR 0011) on this private
    /// directory: full prompt chunks are published to it and restored by any
    /// process that shares the directory, model, namespace and layout.
    /// Off when unset. Requires the prompt cache and a text-only
    /// full-attention model on the paged FP16 KV backend; an unsupported
    /// configuration is refused instead of served without the tier. Also
    /// reads `MLXCEL_EXTERNAL_PREFIX_DIR`.
    #[arg(
        long = "external-prefix-dir",
        value_name = "DIR",
        env = "MLXCEL_EXTERNAL_PREFIX_DIR"
    )]
    pub external_prefix_dir: Option<PathBuf>,

    /// Use the Mooncake Store TCP bridge in --external-prefix-dir instead
    /// of local files. The store manages capacity and eviction.
    #[arg(long)]
    pub external_prefix_mooncake: bool,

    /// Deployment namespace bound into every external prefix key. Replicas
    /// share prefixes only under the same namespace (default `default`).
    #[arg(
        long = "external-prefix-namespace",
        value_name = "NAME",
        env = "MLXCEL_EXTERNAL_PREFIX_NAMESPACE"
    )]
    pub external_prefix_namespace: Option<String>,

    /// Tokens per external prefix chunk (default 256). Must be a multiple of
    /// the paged KV block size (32).
    #[arg(long = "external-prefix-chunk-tokens", value_name = "N")]
    pub external_prefix_chunk_tokens: Option<usize>,

    /// Byte quota of the external prefix directory (default 4 GiB). The least
    /// recently used chunks are evicted to stay under it.
    #[arg(long = "external-prefix-quota-bytes", value_name = "BYTES")]
    pub external_prefix_quota_bytes: Option<u64>,

    /// Seconds an external prefix chunk survives without a lookup (default
    /// 86400).
    #[arg(long = "external-prefix-ttl-seconds", value_name = "SECONDS")]
    pub external_prefix_ttl_seconds: Option<u64>,

    /// Host memory, in bytes, that external prefix reads and writes may stage
    /// at once (default 256 MiB). Publications that do not fit are dropped.
    #[arg(long = "external-prefix-staging-bytes", value_name = "BYTES")]
    pub external_prefix_staging_bytes: Option<usize>,

    /// Milliseconds a request waits for an external prefix restore before it
    /// prefills from its local boundary (default 1000).
    #[arg(long = "external-prefix-restore-timeout-ms", value_name = "MS")]
    pub external_prefix_restore_timeout_ms: Option<u64>,

    /// External prefix restores in flight at once (default 8); further
    /// requests skip the tier.
    #[arg(long = "external-prefix-max-pending-reads", value_name = "N")]
    pub external_prefix_max_pending_reads: Option<usize>,

    /// Queued external prefix publications (default 16); further ones are
    /// dropped.
    #[arg(long = "external-prefix-max-pending-writes", value_name = "N")]
    pub external_prefix_max_pending_writes: Option<usize>,

    /// Immutable weights revision bound into every external prefix key, for
    /// example the hub commit hash. When unset the server hashes the weight
    /// files once at startup.
    #[arg(long = "external-prefix-weights-revision", value_name = "REV")]
    pub external_prefix_weights_revision: Option<String>,
}

impl ExternalPrefixArgs {
    /// Resolve the flags. `Ok(None)` when the tier is off; an error when a
    /// tuning flag is given without the directory or a value is unusable.
    pub fn resolve(&self) -> Result<Option<ExternalPrefixConfig>, String> {
        let Some(dir) = self.external_prefix_dir.clone() else {
            let stray = [
                ("--external-prefix-mooncake", self.external_prefix_mooncake),
                (
                    "--external-prefix-namespace",
                    self.external_prefix_namespace.is_some(),
                ),
                (
                    "--external-prefix-chunk-tokens",
                    self.external_prefix_chunk_tokens.is_some(),
                ),
                (
                    "--external-prefix-quota-bytes",
                    self.external_prefix_quota_bytes.is_some(),
                ),
                (
                    "--external-prefix-ttl-seconds",
                    self.external_prefix_ttl_seconds.is_some(),
                ),
                (
                    "--external-prefix-staging-bytes",
                    self.external_prefix_staging_bytes.is_some(),
                ),
                (
                    "--external-prefix-restore-timeout-ms",
                    self.external_prefix_restore_timeout_ms.is_some(),
                ),
                (
                    "--external-prefix-max-pending-reads",
                    self.external_prefix_max_pending_reads.is_some(),
                ),
                (
                    "--external-prefix-max-pending-writes",
                    self.external_prefix_max_pending_writes.is_some(),
                ),
                (
                    "--external-prefix-weights-revision",
                    self.external_prefix_weights_revision.is_some(),
                ),
            ];
            return match stray.iter().find(|(_, set)| *set) {
                Some((flag, _)) => Err(format!("{flag} requires --external-prefix-dir")),
                None => Ok(None),
            };
        };
        if dir.as_os_str().is_empty() {
            return Err("--external-prefix-dir must not be empty".to_string());
        }
        let mut config = ExternalPrefixConfig::new(dir);
        if self.external_prefix_mooncake {
            if !cfg!(unix) {
                return Err("Mooncake Store requires a Unix socket".into());
            }
            if self.external_prefix_quota_bytes.is_some()
                || self.external_prefix_ttl_seconds.is_some()
            {
                return Err("Mooncake Store does not support filesystem quota or TTL flags".into());
            }
            config.mooncake = true;
        }
        if let Some(namespace) = &self.external_prefix_namespace {
            config.namespace = namespace.clone();
        }
        if let Some(tokens) = self.external_prefix_chunk_tokens {
            config.chunk_tokens = tokens;
        }
        if let Some(bytes) = self.external_prefix_quota_bytes {
            config.quota_bytes = bytes;
        }
        if let Some(seconds) = self.external_prefix_ttl_seconds {
            config.ttl = Duration::from_secs(seconds);
        }
        if let Some(bytes) = self.external_prefix_staging_bytes {
            config.staging_bytes = bytes;
        }
        if let Some(ms) = self.external_prefix_restore_timeout_ms {
            config.restore_timeout = Duration::from_millis(ms);
        }
        if let Some(reads) = self.external_prefix_max_pending_reads {
            config.max_pending_reads = reads;
        }
        if let Some(writes) = self.external_prefix_max_pending_writes {
            config.max_pending_writes = writes;
        }
        config.weights_revision = self.external_prefix_weights_revision.clone();
        for (flag, zero) in [
            ("--external-prefix-namespace", config.namespace.is_empty()),
            ("--external-prefix-chunk-tokens", config.chunk_tokens == 0),
            ("--external-prefix-quota-bytes", config.quota_bytes == 0),
            ("--external-prefix-ttl-seconds", config.ttl.is_zero()),
            ("--external-prefix-staging-bytes", config.staging_bytes == 0),
            (
                "--external-prefix-restore-timeout-ms",
                config.restore_timeout.is_zero(),
            ),
            (
                "--external-prefix-max-pending-reads",
                config.max_pending_reads == 0,
            ),
            (
                "--external-prefix-max-pending-writes",
                config.max_pending_writes == 0,
            ),
            (
                "--external-prefix-weights-revision",
                config.weights_revision.as_deref() == Some(""),
            ),
        ] {
            if zero {
                return Err(format!("{flag} must not be zero or empty"));
            }
        }
        Ok(Some(config))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_without_a_directory_and_tuning_flags_need_it() {
        assert_eq!(ExternalPrefixArgs::default().resolve(), Ok(None));
        let stray = ExternalPrefixArgs {
            external_prefix_chunk_tokens: Some(64),
            ..Default::default()
        };
        assert!(
            stray
                .resolve()
                .unwrap_err()
                .contains("--external-prefix-dir")
        );
    }

    #[test]
    fn flags_override_defaults_and_zero_is_refused() {
        let args = ExternalPrefixArgs {
            external_prefix_dir: Some("/x".into()),
            external_prefix_namespace: Some("team-a".into()),
            external_prefix_chunk_tokens: Some(64),
            external_prefix_restore_timeout_ms: Some(250),
            ..Default::default()
        };
        let config = args.resolve().unwrap().unwrap();
        assert_eq!(config.namespace, "team-a");
        assert_eq!(config.chunk_tokens, 64);
        assert_eq!(config.restore_timeout, Duration::from_millis(250));
        assert_eq!(
            config.quota_bytes,
            ExternalPrefixConfig::DEFAULT_QUOTA_BYTES
        );
        let zero = ExternalPrefixArgs {
            external_prefix_quota_bytes: Some(0),
            ..args
        };
        assert!(zero.resolve().is_err());
    }

    #[derive(clap::Parser, Debug)]
    struct Wrapper {
        #[command(flatten)]
        external_prefix: ExternalPrefixArgs,
    }

    #[test]
    fn mooncake_requires_a_directory_and_rejects_filesystem_limits() {
        use clap::Parser;
        let parse = |args: &[&str]| {
            Wrapper::try_parse_from(args)
                .unwrap()
                .external_prefix
                .resolve()
        };
        assert!(parse(&["test", "--external-prefix-mooncake"]).is_err());
        let args = [
            "test",
            "--external-prefix-mooncake",
            "--external-prefix-dir",
            "/x",
        ];
        if cfg!(unix) {
            assert!(parse(&args).unwrap().unwrap().mooncake);
        } else {
            assert!(parse(&args).is_err());
        }
        for flag in [
            "--external-prefix-quota-bytes",
            "--external-prefix-ttl-seconds",
        ] {
            let mut invalid = args.to_vec();
            invalid.extend([flag, "42"]);
            assert!(parse(&invalid).is_err());
        }
    }

    #[test]
    fn every_documented_flag_parses_from_the_command_line() {
        use clap::Parser;
        let parsed = Wrapper::try_parse_from([
            "test",
            "--external-prefix-dir",
            "/x",
            "--external-prefix-namespace",
            "team-a",
            "--external-prefix-chunk-tokens",
            "64",
            "--external-prefix-quota-bytes",
            "1048576",
            "--external-prefix-ttl-seconds",
            "60",
            "--external-prefix-staging-bytes",
            "65536",
            "--external-prefix-restore-timeout-ms",
            "250",
            "--external-prefix-max-pending-reads",
            "2",
            "--external-prefix-max-pending-writes",
            "3",
            "--external-prefix-weights-revision",
            "abc123",
        ])
        .unwrap();
        let config = parsed.external_prefix.resolve().unwrap().unwrap();
        assert_eq!(config.namespace, "team-a");
        assert_eq!(config.chunk_tokens, 64);
        assert_eq!(config.quota_bytes, 1_048_576);
        assert_eq!(config.ttl, Duration::from_secs(60));
        assert_eq!(config.staging_bytes, 65_536);
        assert_eq!(config.restore_timeout, Duration::from_millis(250));
        assert_eq!(config.max_pending_reads, 2);
        assert_eq!(config.max_pending_writes, 3);
        assert_eq!(config.weights_revision.as_deref(), Some("abc123"));
    }
}
