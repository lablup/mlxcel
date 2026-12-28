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

//! CORS policy for the HTTP server (#244, aligned with llama-server in #1432
//! and with v1.2.0 in #4562).
//!
//! `llama-server` implements CORS in one pre-routing handler (upstream
//! `tools/server/server-http.cpp`, `set_pre_routing_handler`):
//!
//! - With `--cors-origins *` (the default) every response carries
//!   `Access-Control-Allow-Origin`, echoing the request `Origin` while
//!   credentials are enabled. With `localhost` the header is never sent, so a
//!   browser allows same-origin pages only. Any other value is a
//!   comma-separated list, and the `Origin` is echoed when it is on it.
//! - `OPTIONS` is answered by the middleware itself, before authentication and
//!   before routing, with `Access-Control-Allow-Credentials`,
//!   `-Allow-Methods` and `-Allow-Headers` and an empty `text/html` body.
//! - Unless the policy is `*`, a cross-origin request is refused with 403.
//!   Leaving the header out only hides the response: a browser still sends a
//!   simple cross-origin `POST`. See [`CorsPolicy::permits_request`].
//!
//! [`CorsPolicy`] reproduces that, and adds one mlxcel-native origin mode:
//! [`OriginPolicy::AllowList`], reached through `--allowed-origins`
//! (`MLXCEL_ALLOWED_ORIGINS`, #244). It validates its entries at startup and
//! only decides the response header; it refuses no HTTP request. The two
//! spellings are mutually exclusive at the CLI, so exactly one origin rule is
//! ever in force.

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use super::AppState;
use super::listen::LocalAddr;
use super::transport::{DEFAULT_CORS_HEADERS, DEFAULT_CORS_METHODS, DEFAULT_CORS_ORIGINS};

/// The special `--cors-origins` value that allows same-origin requests only.
pub(crate) const CORS_ORIGINS_LOCALHOST: &str = "localhost";

/// How the `Access-Control-Allow-Origin` value is decided.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OriginPolicy {
    /// b10621 `--cors-origins *`. With credentials enabled the request
    /// `Origin` is echoed back; with credentials disabled the literal `*` is
    /// emitted, which is what upstream's `else` branch produces.
    Wildcard,
    /// `--cors-origins localhost`: same-origin requests only. Another port on
    /// localhost is another origin and may be an untrusted app.
    Localhost,
    /// `--cors-origins <list>`: same-origin requests and these origins.
    List(Vec<HeaderValue>),
    /// mlxcel `--allowed-origins` (#244): reflect the request `Origin` only
    /// when it is one of these validated origins, and emit nothing otherwise.
    AllowList(Vec<HeaderValue>),
}

/// The resolved CORS policy, built once at startup and consumed per request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorsPolicy {
    pub origins: OriginPolicy,
    /// `Access-Control-Allow-Methods` sent on a preflight.
    pub methods: HeaderValue,
    /// `Access-Control-Allow-Headers` sent on a preflight.
    pub headers: HeaderValue,
    /// `Access-Control-Allow-Credentials` sent on a preflight, and the switch
    /// that turns `*` into an echoed `Origin`.
    pub credentials: bool,
}

impl Default for CorsPolicy {
    fn default() -> Self {
        Self {
            origins: OriginPolicy::Wildcard,
            methods: HeaderValue::from_static(DEFAULT_CORS_METHODS),
            headers: HeaderValue::from_static(DEFAULT_CORS_HEADERS),
            credentials: true,
        }
    }
}

impl CorsPolicy {
    /// Build the policy from the resolved CLI values.
    ///
    /// `allow_list` is the validated `--allowed-origins` set; when it is
    /// non-empty it selects [`OriginPolicy::AllowList`] and `cors_origins` is
    /// ignored, which is safe because the CLI rejects setting both.
    pub fn resolve(
        cors_origins: &str,
        cors_methods: &str,
        cors_headers: &str,
        credentials: bool,
        allow_list: Option<Vec<HeaderValue>>,
    ) -> anyhow::Result<Self> {
        let header_value = |flag: &str, raw: &str| -> anyhow::Result<HeaderValue> {
            HeaderValue::from_str(raw).map_err(|_| {
                anyhow::anyhow!(
                    "invalid {flag} value {raw:?}: it must be a valid HTTP header value (no \
                     control characters and no newlines)"
                )
            })
        };

        let origins = match allow_list {
            Some(list) if !list.is_empty() => OriginPolicy::AllowList(list),
            _ => match cors_origins.trim() {
                DEFAULT_CORS_ORIGINS => OriginPolicy::Wildcard,
                CORS_ORIGINS_LOCALHOST => OriginPolicy::Localhost,
                list => OriginPolicy::List(
                    list.split(',')
                        .map(str::trim)
                        .filter(|entry| !entry.is_empty())
                        .map(|entry| header_value("--cors-origins", entry))
                        .collect::<anyhow::Result<_>>()?,
                ),
            },
        };

        Ok(Self {
            origins,
            methods: header_value("--cors-methods", cors_methods)?,
            headers: header_value("--cors-headers", cors_headers)?,
            credentials,
        })
    }

    /// The `Access-Control-Allow-Origin` value for a request carrying
    /// `origin`, or `None` when the header is omitted entirely.
    ///
    /// Under [`OriginPolicy::Wildcard`] with credentials enabled the value is
    /// the request `Origin` verbatim, including the empty string when the
    /// request carries no `Origin`. That empty header is what b10621 emits
    /// (`res.set_header("Access-Control-Allow-Origin", req.get_header_value("Origin"))`
    /// on a request with no `Origin` yields an empty value), and reproducing
    /// it keeps a non-browser client's view of the two servers identical.
    pub(crate) fn allow_origin(&self, origin: Option<&HeaderValue>) -> Option<HeaderValue> {
        match &self.origins {
            OriginPolicy::Wildcard if self.credentials => {
                Some(origin.cloned().unwrap_or_else(empty_header_value))
            }
            OriginPolicy::Wildcard => Some(HeaderValue::from_static(DEFAULT_CORS_ORIGINS)),
            OriginPolicy::Localhost => None,
            OriginPolicy::List(list) | OriginPolicy::AllowList(list) => match origin {
                Some(value) if list.contains(value) => Some(value.clone()),
                _ => None,
            },
        }
    }

    /// Whether a WebSocket upgrade may proceed (#2042).
    ///
    /// Browsers do not apply CORS to WebSocket upgrades, so the server has to
    /// check `Origin` itself. An absent `Origin` is accepted: browsers always
    /// send one on an upgrade, and non-browser clients do not. A present value
    /// (including `null`) must satisfy the rule of the policy. `credentials`
    /// plays no part.
    pub(crate) fn permits_websocket_origin(&self, headers: &HeaderMap) -> bool {
        let Some(origin) = headers.get(header::ORIGIN) else {
            return true;
        };
        match &self.origins {
            OriginPolicy::Wildcard => true,
            OriginPolicy::Localhost => is_same_origin(origin, header_text(headers, header::HOST)),
            OriginPolicy::List(list) => {
                list.contains(origin) || is_same_origin(origin, header_text(headers, header::HOST))
            }
            OriginPolicy::AllowList(list) => list.contains(origin),
        }
    }

    /// llama-server's cross-origin guard: whether the request may reach a
    /// route at all.
    ///
    /// Only `--cors-origins` values other than `*` refuse anything. A request
    /// with an `Origin` must be same-origin or on the list. One without is a
    /// non-browser client, or a browser `GET` that `Sec-Fetch-Site` gives
    /// away; a cross-site one is let through only when it opens the UI.
    ///
    /// On a loopback connection the `Host` must also name loopback or a listed
    /// origin. Otherwise a page whose own name resolves to 127.0.0.1 (DNS
    /// rebinding) would count as same-origin.
    fn permits_request(&self, request: &Request<Body>, api_prefix: &str) -> bool {
        let list: &[HeaderValue] = match &self.origins {
            OriginPolicy::Wildcard | OriginPolicy::AllowList(_) => return true,
            OriginPolicy::Localhost => &[],
            OriginPolicy::List(list) => list,
        };
        let headers = request.headers();
        // HTTP/2 carries the host in the request target instead of the header.
        let host = headers
            .get(header::HOST)
            .and_then(|value| value.to_str().ok())
            .or_else(|| request.uri().authority().map(|value| value.as_str()))
            .unwrap_or("");
        let on_loopback = request
            .extensions()
            .get::<LocalAddr>()
            .is_some_and(|local| local.0.ip().to_canonical().is_loopback());
        if on_loopback
            && !host_names_this_machine(host)
            && !list.iter().any(|allowed| is_same_origin(allowed, host))
        {
            return false;
        }
        if let Some(origin) = headers
            .get(header::ORIGIN)
            .filter(|value| !value.is_empty())
        {
            return is_same_origin(origin, host) || list.contains(origin);
        }
        if matches!(
            header_text(headers, "sec-fetch-site"),
            "cross-site" | "same-site"
        ) {
            return request.method() == Method::GET
                && header_text(headers, "sec-fetch-mode") == "navigate"
                && is_ui_path(request.uri().path(), api_prefix);
        }
        true
    }

    /// Add the header [`Self::allow_origin`] decided on. A list answers
    /// differently per origin, so caches are told with `Vary`.
    fn insert_allow_origin(&self, response: &mut Response, value: Option<HeaderValue>) {
        let Some(value) = value else { return };
        let headers = response.headers_mut();
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, value);
        if matches!(self.origins, OriginPolicy::List(_)) {
            headers.append(header::VARY, HeaderValue::from_static("Origin"));
        }
    }

    /// The three headers b10621 adds to a preflight response.
    pub(crate) fn preflight_headers(&self) -> [(HeaderName, HeaderValue); 3] {
        [
            (
                header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
                HeaderValue::from_static(if self.credentials { "true" } else { "false" }),
            ),
            (header::ACCESS_CONTROL_ALLOW_METHODS, self.methods.clone()),
            (header::ACCESS_CONTROL_ALLOW_HEADERS, self.headers.clone()),
        ]
    }
}

fn empty_header_value() -> HeaderValue {
    HeaderValue::from_static("")
}

/// A header as text, empty when it is absent or not visible ASCII.
fn header_text(headers: &HeaderMap, name: impl header::AsHeaderName) -> &str {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
}

/// Whether `origin` is `scheme://` followed by exactly `host` (a `Host` value,
/// port included). The scheme is not compared, because behind a TLS proxy the
/// server does not know the one the browser used.
fn is_same_origin(origin: &HeaderValue, host: &str) -> bool {
    !host.is_empty()
        && origin
            .to_str()
            .ok()
            .and_then(|text| text.split_once("://"))
            .is_some_and(|(_, authority)| authority.eq_ignore_ascii_case(host))
}

/// Whether a `Host` value names loopback or the unspecified address, which
/// also reaches only this machine. The port is ignored.
fn host_names_this_machine(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split_once(']').map_or("", |(name, _)| name),
        None => host.split(':').next().unwrap_or(""),
    };
    name.eq_ignore_ascii_case("localhost")
        || name.parse::<std::net::IpAddr>().is_ok_and(|address| {
            let address = address.to_canonical();
            address.is_loopback() || address.is_unspecified()
        })
}

/// Paths a link on another site may open: `/`, as upstream, and the bundled
/// WebUI.
fn is_ui_path(path: &str, api_prefix: &str) -> bool {
    path.strip_prefix(api_prefix)
        .is_some_and(|rest| matches!(rest, "" | "/" | "/webui") || rest.starts_with("/webui/"))
}

fn cross_origin_response() -> Response {
    (
        StatusCode::FORBIDDEN,
        axum::Json(serde_json::json!({
            "error": {
                "message": "Cross-origin request not allowed (see --cors-origins)",
                "type": "permission_error",
                "code": 403,
            }
        })),
    )
        .into_response()
}

/// Axum middleware implementing the b10621 pre-routing CORS handler.
///
/// Mounted OUTSIDE the API-key middleware so a preflight is answered without
/// credentials, exactly as upstream does ("browsers don't include
/// Authorization header"). Because it runs before routing, an `OPTIONS` to an
/// unrouted path is answered 200 here rather than 404, which is also what the
/// upstream pre-routing handler does.
///
/// Used by: `crate::server::create_app`.
pub(crate) async fn cors_middleware(
    State(state): State<AppState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    // The policy itself stays behind the shared `Arc<ServerConfig>`; only the
    // handful of header values a response actually carries is cloned.
    let config = &state.config;
    apply_cors_policy(&config.cors_policy, &config.api_prefix, request, next).await
}

/// The policy application shared by the single-model middleware above and the
/// router-mode top level (issue #1438), which carries its own state type.
pub(crate) async fn apply_cors_policy(
    policy: &CorsPolicy,
    api_prefix: &str,
    request: Request<Body>,
    next: Next,
) -> Response {
    let allow_origin = policy.allow_origin(request.headers().get(header::ORIGIN));

    if request.method() == Method::OPTIONS {
        let preflight = policy.preflight_headers();
        let mut response = (
            StatusCode::OK,
            [(header::CONTENT_TYPE, HeaderValue::from_static("text/html"))],
            "",
        )
            .into_response();
        for (name, value) in preflight {
            response.headers_mut().insert(name, value);
        }
        policy.insert_allow_origin(&mut response, allow_origin);
        return response;
    }

    let mut response = if policy.permits_request(&request, api_prefix) {
        next.run(request).await
    } else {
        tracing::warn!(
            "(CORS) rejected cross-origin request: {} {}, host = {:?}, origin = {:?}",
            request.method(),
            request.uri().path(),
            request.headers().get(header::HOST),
            request.headers().get(header::ORIGIN),
        );
        cross_origin_response()
    };
    policy.insert_allow_origin(&mut response, allow_origin);
    response
}

/// Parse and validate comma-split origin strings into header values.
///
/// Each entry is trimmed. Blank entries (for example a stray trailing comma)
/// are skipped, but a value that contains nothing but blank entries is a
/// configuration error rather than a silent "no origins" result, because the
/// operator clearly intended to set a policy. Every surviving entry must be a
/// bare origin: a `scheme://host[:port]` with an `http`/`https` scheme and an
/// authority, and nothing else: no path (not even a bare trailing slash), no
/// query, no fragment, no userinfo, and no control characters. A browser
/// `Origin` header never carries any of those, so a value that included one
/// could only ever silently never match; rejecting it at startup surfaces the
/// misconfiguration instead. Valid values are preserved verbatim (only
/// trimmed) so they match the browser-sent `Origin` header exactly.
///
/// Returns an [`Err`] naming the offending value on the first invalid entry,
/// so the failure is surfaced clearly at startup instead of being dropped.
pub(crate) fn parse_allowed_origins(raw: &[String]) -> anyhow::Result<Vec<HeaderValue>> {
    let mut origins = Vec::new();
    for entry in raw {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        validate_origin(trimmed)?;
        let value = HeaderValue::from_str(trimmed).map_err(|_| {
            anyhow::anyhow!(
                "invalid --allowed-origins value '{trimmed}': origins must be a bare \
                 scheme://host[:port] with no path, query, or userinfo, e.g. \
                 https://app.example.com"
            )
        })?;
        origins.push(value);
    }

    if !raw.is_empty() && origins.is_empty() {
        anyhow::bail!(
            "--allowed-origins was set but contained no usable origin (every entry was \
             blank); remove the flag to keep the default permissive policy, or provide at \
             least one origin like https://app.example.com"
        );
    }

    Ok(origins)
}

/// Validate that `value` is a bare origin (`scheme://host[:port]`).
///
/// An origin has a scheme, an authority, and nothing else: no path, query,
/// fragment, or userinfo. `http::Uri` normalizes an empty path to `/`, so it
/// cannot tell `https://host` apart from `https://host/`; we therefore inspect
/// the raw authority substring directly to reject a trailing slash, path,
/// query, fragment, or `user@` userinfo (none of which a browser `Origin` ever
/// carries, so any of them could only ever silently never match), then parse
/// with [`axum::http::Uri`] to confirm a known scheme, a well-formed authority,
/// and the absence of control characters.
fn validate_origin(value: &str) -> anyhow::Result<()> {
    let bad = || {
        anyhow::anyhow!(
            "invalid --allowed-origins value '{value}': origins must be a bare \
             scheme://host[:port] with no path, query, or userinfo, e.g. \
             https://app.example.com"
        )
    };

    // Structural check on the raw string. The authority is everything after the
    // first `://`; a browser `Origin` is exactly `scheme://host[:port]`, so the
    // authority must not contain a path separator (`/`, which also catches a
    // bare trailing slash), a query (`?`), a fragment (`#`), or userinfo (`@`).
    // This is done on the raw text because `http::Uri::path()` reports an empty
    // path as `/`, hiding a configured trailing slash from a parsed-path check.
    let authority_raw = value
        .split_once("://")
        .map(|(_, rest)| rest)
        .ok_or_else(bad)?;
    if authority_raw.is_empty()
        || authority_raw.contains('/')
        || authority_raw.contains('?')
        || authority_raw.contains('#')
        || authority_raw.contains('@')
    {
        return Err(bad());
    }

    // Structural parse: confirm an http/https scheme, a well-formed authority,
    // and reject control characters or otherwise malformed authorities.
    let uri: axum::http::Uri = value.parse().map_err(|_| bad())?;
    let scheme_ok = matches!(uri.scheme_str(), Some("http") | Some("https"));
    let has_authority = uri.authority().is_some();

    if scheme_ok && has_authority {
        Ok(())
    } else {
        Err(bad())
    }
}

#[cfg(test)]
#[path = "cors_tests.rs"]
mod cors_tests;
