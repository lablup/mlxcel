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

//! llama-server b10621 Web UI, built-in tools, MCP, CORS-proxy, and agent
//! options (issue #1435, epic #1431).
//!
//! Every surface in this group exists for b10621's embedded browser UI:
//! `--ui` serves the upstream bundle by default, `--path` replaces it with a
//! directory, `--tools` / `--tools-runtime` expose server-executed tools to
//! that UI through `/tools` (upstream's own developer docs mark the endpoint
//! UI-internal and tell applications not to use it), `--mcp-servers-config` /
//! `--mcp-servers-json` feed the same endpoint from stdio MCP child
//! processes, `--ui-mcp-proxy` opens the generic `/cors-proxy` URL proxy so
//! the browser can reach remote MCP servers, and `--agent` turns the proxy
//! and every built-in tool on at once. mlxcel accepts the `--ui`/`--webui`
//! flag pair for its bundled WebUI, serves no `/tools` endpoint, runs none of
//! b10621's built-in tools, and does not serve arbitrary static directories.
//!
//! The two MCP server-set flags are the exception (#1457): together with the
//! mlxcel opt-in `--mcp-tools` they configure the server-side MCP tool loop,
//! a product feature outside b10621 compatibility that is reached through
//! the `/v1/responses` built-in `mcp` tool, not through `/tools`. Without
//! `--mcp-tools` either flag, or its `LLAMA_ARG_MCP_SERVERS_*` variable,
//! still fails startup, so a variable inherited from a llama.cpp deployment
//! never starts a process on its own.
//!
//! The classification is now split between #1435 and #1838: the flags parse,
//! `--ui`/`--webui` enable mlxcel's bundled WebUI, the negative forms
//! (`--no-ui`, `--no-webui`, `--no-agent`, `--no-ui-mcp-proxy`,
//! `--no-webui-mcp-proxy`) are accepted as disables/no-ops, and every
//! unsupported adjacent surface fails startup with a one-line diagnostic
//! naming the supported alternative, before the model load. Only the
//! `--webui` / `--no-webui` pair is listed in `--help` (#1900); every other
//! argument in the group, `--ui` and `--no-ui` included, stays hidden. The
//! `/tools` and `/cors-proxy` routes are mounted as b10621's own
//! disabled-feature stubs: 403 with
//! `{"error":{"message":"this feature is disabled","type":"feature_disabled"}}`,
//! which is exactly what upstream answers when the features are off.
//! Because the CORS proxy is refused rather than implemented, no loopback,
//! link-local, metadata-service, or DNS-rebinding allowlist is needed: the
//! SSRF surface does not exist here by construction.
//!
//! Environment forms: the value-taking options bind their `LLAMA_ARG_*`
//! variable through clap. The three value-less bool pairs (`LLAMA_ARG_UI`,
//! `LLAMA_ARG_AGENT`, `LLAMA_ARG_UI_MCP_PROXY`) resolve at runtime through
//! [`crate::cli::ggml_compat_args::env_bool_pair`], b10621's
//! `parse_bool_value` rules with the `LLAMA_ARG_NO_*` alias meaning false,
//! so `LLAMA_ARG_UI=0` is the disabled `--no-ui` form and `LLAMA_ARG_UI=on`
//! enables mlxcel's bundled WebUI.
//!
//! Used by: mlxcel serve, mlxcel-server.
//!
//! Upstream reference:
//! <https://github.com/ggml-org/llama.cpp/blob/c1d0e7a004015f23bc0233470b747b596f29b264/common/arg.cpp>

use clap::Args;

use crate::cli::ggml_compat_args::env_bool_pair;

/// `--help` section that holds the visible `--webui` / `--no-webui` pair on
/// both `mlxcel serve` and `mlxcel-server`. Set per argument rather than with
/// `next_help_heading`, so it cannot bleed into the flag groups flattened
/// after this one.
pub const WEBUI_HELP_HEADING: &str = "WebUI Options";

/// `--help` section of the server-side MCP tool loop flags (issue #1457).
pub const MCP_HELP_HEADING: &str = "MCP Tool Options";

/// llama-server b10621 Web UI / tools / MCP / agent compatibility surface.
///
/// The `--webui` / `--no-webui` pair is mlxcel's own product flag for the
/// bundled WebUI, so it is visible here under its own
/// [`WEBUI_HELP_HEADING`] (#1900); `--ui` / `--no-ui` stay hidden aliases of
/// it for b10621 compatibility. The MCP flags are visible under
/// [`MCP_HELP_HEADING`]: `--mcp-tools` and its bounds are mlxcel product
/// flags, and the two b10621 server-set spellings are accepted only together
/// with that opt-in ([`crate::server::mcp::resolve_mcp_startup`], #1457).
/// Every other argument is a hidden llama-server compatibility surface that
/// fails startup in [`Self::ensure_supported`].
#[derive(Debug, Clone, Default, Args)]
pub struct UiCompatArgs {
    /// Serve the bundled browser WebUI at <api-prefix>/webui/ with its
    /// authenticated UI API. Without --api-key or --api-key-file it is only
    /// allowed on an interactive loopback terminal, which prints a generated
    /// session key once. Off by default; also enabled by LLAMA_ARG_UI.
    #[arg(
        long = "webui",
        alias = "ui",
        help_heading = WEBUI_HELP_HEADING,
        action = clap::ArgAction::SetTrue,
        overrides_with = "no_ui"
    )]
    pub ui: bool,

    /// Explicitly disable the bundled WebUI (the default). The last of
    /// --webui and --no-webui on the command line wins.
    #[arg(
        long = "no-webui",
        alias = "no-ui",
        help_heading = WEBUI_HELP_HEADING,
        action = clap::ArgAction::SetTrue,
        overrides_with = "ui"
    )]
    pub no_ui: bool,

    /// b10621 `--ui-config` / `--webui-config`: inline JSON configuring the
    /// Web UI. Rejected at startup with the UI diagnostic.
    #[arg(
        long = "ui-config",
        alias = "webui-config",
        value_name = "JSON",
        env = "LLAMA_ARG_UI_CONFIG",
        hide = true
    )]
    pub ui_config: Option<String>,

    /// b10621 `--ui-config-file` / `--webui-config-file`: a file configuring
    /// the Web UI. Rejected at startup with the UI diagnostic.
    #[arg(
        long = "ui-config-file",
        alias = "webui-config-file",
        value_name = "PATH",
        env = "LLAMA_ARG_UI_CONFIG_FILE",
        hide = true
    )]
    pub ui_config_file: Option<String>,

    /// b10621 `--path`: serve a static directory at `/` in place of the
    /// embedded UI bundle (only effective there when the UI is on).
    /// Rejected at startup: mlxcel serves only its bundled WebUI shell.
    #[arg(
        long = "path",
        value_name = "PATH",
        env = "LLAMA_ARG_STATIC_PATH",
        hide = true
    )]
    pub static_path: Option<String>,

    /// b10621 `--tools`: comma-separated built-in tools executed by the
    /// server for its browser-UI agent. Rejected at startup.
    #[arg(
        long = "tools",
        value_name = "TOOL1,TOOL2,...",
        env = "LLAMA_ARG_TOOLS",
        hide = true
    )]
    pub tools: Option<String>,

    /// b10621 `--tools-runtime`: where those tools execute (`docker:`,
    /// `podman:`, `ssh:`). Rejected at startup.
    #[arg(
        long = "tools-runtime",
        value_name = "OPTION",
        env = "LLAMA_ARG_TOOLS_RUNTIME",
        hide = true
    )]
    pub tools_runtime: Option<String>,

    /// Enable the server-side MCP tool loop on /v1/responses: the stdio MCP
    /// servers named by --mcp-servers-config or --mcp-servers-json are
    /// started as child processes with this server's privileges, and a
    /// request's built-in `mcp` tool can call their tools. Off by default.
    /// Refused on a non-loopback listener without --api-key or
    /// --api-key-file.
    #[arg(
        long = "mcp-tools",
        help_heading = MCP_HELP_HEADING,
        action = clap::ArgAction::SetTrue
    )]
    pub mcp_tools: bool,

    /// File with the MCP servers to start, in the Cursor-compatible
    /// {"mcpServers": {"<name>": {"command", "args", "env"}}} format (stdio
    /// servers only). Requires --mcp-tools; without it startup fails.
    #[arg(
        long = "mcp-servers-config",
        value_name = "PATH",
        env = "LLAMA_ARG_MCP_SERVERS_CONFIG",
        hide_env_values = true,
        help_heading = MCP_HELP_HEADING
    )]
    pub mcp_servers_config: Option<String>,

    /// The same MCP server set as inline JSON. Requires --mcp-tools; pass
    /// either this or --mcp-servers-config, not both. The document can hold
    /// credentials in its `env` entries, so --help never prints the value
    /// of either variable.
    #[arg(
        long = "mcp-servers-json",
        value_name = "JSON",
        env = "LLAMA_ARG_MCP_SERVERS_JSON",
        hide_env_values = true,
        help_heading = MCP_HELP_HEADING
    )]
    pub mcp_servers_json: Option<String>,

    /// Most model turns in one response that may be followed by MCP tool
    /// execution. A response that still asks for tools after that ends as
    /// `incomplete` with reason `max_tool_rounds`.
    #[arg(
        long = "mcp-max-tool-rounds",
        value_name = "N",
        default_value_t = crate::server::mcp::config::DEFAULT_MAX_TOOL_ROUNDS,
        help_heading = MCP_HELP_HEADING
    )]
    pub mcp_max_tool_rounds: usize,

    /// Seconds one MCP tool call (or one MCP server start) may take before
    /// the server process is killed and the call reported as failed.
    #[arg(
        long = "mcp-tool-timeout",
        value_name = "SECONDS",
        default_value_t = crate::server::mcp::config::DEFAULT_TOOL_TIMEOUT_SECS,
        help_heading = MCP_HELP_HEADING
    )]
    pub mcp_tool_timeout: u64,

    /// Most bytes of text one MCP tool call may hand to the model. Longer
    /// output is truncated; a single message over four times this size
    /// fails the call.
    #[arg(
        long = "mcp-max-output-bytes",
        value_name = "BYTES",
        default_value_t = crate::server::mcp::config::DEFAULT_MAX_OUTPUT_BYTES,
        help_heading = MCP_HELP_HEADING
    )]
    pub mcp_max_output_bytes: usize,

    /// b10621 `--ui-mcp-proxy` / `--webui-mcp-proxy`: enable the generic
    /// `/cors-proxy` URL proxy for the browser UI. Rejected at startup: a
    /// pure SSRF surface with no mlxcel counterpart.
    #[arg(
        long = "ui-mcp-proxy",
        alias = "webui-mcp-proxy",
        hide = true,
        default_value_t = false
    )]
    pub ui_mcp_proxy: bool,

    /// b10621 `--no-ui-mcp-proxy` / `--no-webui-mcp-proxy`: the proxy's off
    /// switch, upstream's default; accepted as inert.
    #[arg(
        long = "no-ui-mcp-proxy",
        alias = "no-webui-mcp-proxy",
        hide = true,
        default_value_t = false
    )]
    pub no_ui_mcp_proxy: bool,

    /// `--ui-mcp-proxy-allow-private-urls` (v1.2.0). Upstream reads it only
    /// with `--ui-mcp-proxy`, which is rejected, so on its own it is inert.
    #[arg(long = "ui-mcp-proxy-allow-private-urls", hide = true)]
    pub ui_mcp_proxy_allow_private_urls: bool,

    /// `--ui-agent` (v1.2.0): deprecated and ignored upstream, ignored here.
    #[arg(long = "ui-agent", hide = true)]
    pub ui_agent: bool,

    /// b10621 `--agent` (`-ag`): enable the CORS proxy plus every built-in
    /// tool for the browser-UI agent. Rejected at startup.
    #[arg(long = "agent", hide = true, default_value_t = false)]
    pub agent: bool,

    /// b10621 `--no-agent` (`-no-ag`): agent mode's off switch, upstream's
    /// default; accepted as inert.
    #[arg(long = "no-agent", hide = true, default_value_t = false)]
    pub no_agent: bool,
}

impl UiCompatArgs {
    /// Resolve the three value-less bool pairs from their `LLAMA_ARG_*`
    /// variables with b10621's `parse_bool_value` rules. A CLI flag wins
    /// over the environment; an unrecognized value fails startup exactly as
    /// upstream throws.
    pub fn apply_env_bindings(&mut self) -> Result<(), (&'static str, String)> {
        bind_pair("LLAMA_ARG_UI", &mut self.ui, &mut self.no_ui)?;
        bind_pair(
            "LLAMA_ARG_UI_MCP_PROXY",
            &mut self.ui_mcp_proxy,
            &mut self.no_ui_mcp_proxy,
        )?;
        bind_pair("LLAMA_ARG_AGENT", &mut self.agent, &mut self.no_agent)?;
        Ok(())
    }

    /// Return whether the bundled WebUI is enabled after CLI/env precedence.
    /// Unsupported adjacent llama-server UI surfaces still fail below.
    pub fn webui_enabled(&self) -> Result<bool, String> {
        self.ensure_supported()?;
        Ok(self.ui && !self.no_ui)
    }

    /// Refuse every unsupported form in the old llama-server browser surface.
    /// The bundled WebUI flag pair is handled separately by [`Self::webui_enabled`].
    pub fn ensure_supported(&self) -> Result<(), String> {
        if self.ui_config.is_some() {
            return Err(reject(
                "--ui-config",
                "it configures llama-server's web UI; mlxcel's bundled WebUI does not consume upstream UI JSON",
            ));
        }
        if self.ui_config_file.is_some() {
            return Err(reject(
                "--ui-config-file",
                "it configures llama-server's web UI; mlxcel's bundled WebUI does not consume upstream UI JSON files",
            ));
        }
        if self.static_path.is_some() {
            return Err(reject(
                "--path",
                "it replaces llama-server's web UI bundle; mlxcel serves only the compiled-in WebUI shell",
            ));
        }
        if self.tools.is_some() {
            return Err(reject(
                "--tools",
                "server-executed tools exist for llama-server's browser-UI agent (its /tools endpoint is UI-internal); mlxcel executes no server-side tools. Client-declared `tools` in chat requests are still parsed for tool calls",
            ));
        }
        if self.tools_runtime.is_some() {
            return Err(reject(
                "--tools-runtime",
                "it selects where llama-server executes its built-in tools, and mlxcel executes none",
            ));
        }
        // The MCP server set starts child processes, so it needs the mlxcel
        // opt-in beside it (#1457). This is what keeps an inherited
        // LLAMA_ARG_MCP_SERVERS_* variable from spawning anything.
        if !self.mcp_tools {
            let flag = if self.mcp_servers_config.is_some() {
                Some("--mcp-servers-config")
            } else if self.mcp_servers_json.is_some() {
                Some("--mcp-servers-json")
            } else {
                None
            };
            if let Some(flag) = flag {
                return Err(reject(
                    flag,
                    "without --mcp-tools. It (or its LLAMA_ARG_MCP_SERVERS_* variable) configures MCP child processes that run with this server's privileges, and mlxcel starts them only with the explicit --mcp-tools opt-in, which enables the server-side MCP tool loop on /v1/responses. Add --mcp-tools, or remove the MCP server configuration",
                ));
            }
        }
        if self.ui_mcp_proxy {
            return Err(reject(
                "--ui-mcp-proxy/--webui-mcp-proxy",
                "the CORS proxy is a generic URL proxy for llama-server's browser UI, an SSRF surface by construction, and mlxcel does not implement it; /cors-proxy answers b10621's 403 feature_disabled",
            ));
        }
        if self.agent {
            return Err(reject(
                "--agent",
                "agent mode enables llama-server's built-in tools plus its CORS proxy, and mlxcel implements neither (--no-agent is accepted as a no-op)",
            ));
        }
        Ok(())
    }

    /// Compatibility wrapper for older tests and call sites.
    pub fn ensure_inert(&self) -> Result<(), String> {
        self.ensure_supported()
    }
}

/// Resolve one `--x` / `--no-x` pair from its variable. A CLI flag
/// outranks the environment; `LLAMA_ARG_NO_*` wins inside
/// [`env_bool_pair`], matching upstream's `get_value_from_env`.
fn bind_pair(
    var: &'static str,
    positive: &mut bool,
    negative: &mut bool,
) -> Result<(), (&'static str, String)> {
    if *positive || *negative {
        return Ok(());
    }
    match env_bool_pair(var) {
        None => Ok(()),
        Some(Ok(true)) => {
            *positive = true;
            Ok(())
        }
        Some(Ok(false)) => {
            *negative = true;
            Ok(())
        }
        Some(Err(raw)) => Err((var, raw)),
    }
}

fn reject(flag: &str, reason: &str) -> String {
    format!("{flag} is not supported: {reason}.")
}

#[cfg(test)]
#[path = "ui_compat_args_tests.rs"]
mod tests;
