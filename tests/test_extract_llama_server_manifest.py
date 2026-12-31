# Copyright 2025-2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Source parsing of scripts/compat/extract_llama_server_manifest.py.

The fixtures keep the shapes llama.cpp v1.2.0 introduced, each of which the
b10621 extractor misread without an error.
"""

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/compat/extract_llama_server_manifest.py"
)
SPEC = importlib.util.spec_from_file_location("extract_llama_server_manifest", SCRIPT)
extractor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extractor)

SERVER = """
    ctx_http.get ("/health",       ex_wrapper(routes.get_health));
    ctx_http.ws  ("/v1/realtime",  routes.ws_realtime);
    auto register_router_routes = [&](server_http_context & ctx) {
        ctx.post("/models/load",   ex_wrapper(models_routes->post_router_models_load));
        ctx.del ("/models",        ex_wrapper(models_routes->del_router_models));
    };
    ctx_http.get ("/tools",        ex_wrapper(tools.handle_get));
    ctx_http.get ("/tools",        ex_wrapper(res_403));
"""
SERVICE = """
    res = cli.Get(path);
    ctx->get ("/service/status", wrap(get_status));
"""
HTTP = "register_gcp_compat set_mount_point"

SCHEMA = """
std::vector<std::unique_ptr<field>> make_llama_cmpl_schema(const common_params & params_base, task_params & params) {
    add((new field_num("seed", params.seed))
        ->set_desc("completion seed"));

    add((new field_num("repeat_penalty", params.repeat))
        ->add_alias("repetition_penalty")
        ->set_desc("penalty"));

    return fields;
}

std::vector<std::unique_ptr<field>> make_tts_schema(server_task & task) {
    add((new field_num("seed", task.seed))
        ->set_desc("speech seed"));

    add((new field_num("loudness", task.loudness))
        ->set_desc("speech loudness"));

    return fields;
}
"""


class ParseRoutes(unittest.TestCase):
    def parse(self, server=SERVER, service=SERVICE, conditions=None):
        with mock.patch.object(extractor, "ROUTE_CONDITIONS", conditions or {}):
            return extractor.parse_routes(
                {"server.cpp": server, "server-service.cpp": service}, HTTP
            )

    def test_router_websocket_and_service_routes_are_found_once(self):
        ids = [r["id"] for r in self.parse() if "${" not in r["id"]]
        self.assertEqual(
            ids,
            [
                "GET /health",
                "GET /v1/realtime",
                "POST /models/load",
                "DELETE /models",
                "GET /tools",
                "GET /service/status",
            ],
        )

    def test_a_source_without_routes_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "server-service.cpp no longer"):
            self.parse(service="")

    def test_a_condition_for_a_missing_route_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "unregistered routes"):
            self.parse(conditions={("GET", "/gone"): "router-mode"})


class ParseSchema(unittest.TestCase):
    def test_only_completion_fields_are_read(self):
        fields = {f["field"]: f for f in extractor.parse_schema(SCHEMA)}
        self.assertEqual(sorted(fields), ["repeat_penalty", "seed"])
        self.assertEqual(fields["seed"]["description"], "completion seed")
        self.assertEqual(fields["repeat_penalty"]["aliases"], ["repetition_penalty"])

    def test_a_missing_completion_schema_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "make_llama_cmpl_schema"):
            extractor.parse_schema("int main() {\n}\n")


if __name__ == "__main__":
    unittest.main()
