{{/*
Chart name, truncated to the DNS label limit.
*/}}
{{- define "mlxcel.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "mlxcel.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "mlxcel.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "mlxcel.selectorLabels" -}}
app.kubernetes.io/name: {{ include "mlxcel.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "mlxcel.labels" -}}
helm.sh/chart: {{ include "mlxcel.chart" . }}
{{ include "mlxcel.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "mlxcel.image" -}}
{{- if .Values.image.digest }}
{{- printf "%s@%s" .Values.image.repository .Values.image.digest }}
{{- else }}
{{- printf "%s:%s" .Values.image.repository (default (printf "v%s-cuda13" .Chart.AppVersion) .Values.image.tag) }}
{{- end }}
{{- end }}

{{/*
Validate the values that templates cannot express safely. Rendered once from
the Deployment so every install fails early with a readable message.
*/}}
{{- define "mlxcel.validate" -}}
{{- $sc := .Values.podSecurityContext }}
{{- if not $sc.runAsNonRoot }}
{{- fail "podSecurityContext.runAsNonRoot must be true: the chart runs no root container" }}
{{- end }}
{{- if or (not $sc.runAsUser) (eq (int $sc.runAsUser) 0) }}
{{- fail "podSecurityContext.runAsUser must be a non-zero uid" }}
{{- end }}
{{- range $field := list "runAsGroup" "fsGroup" }}
{{- if and (hasKey $sc $field) (eq (int (index $sc $field)) 0) }}
{{- fail (printf "podSecurityContext.%s must not be 0 (the root group)" $field) }}
{{- end }}
{{- end }}
{{- if .Values.router.enabled }}
{{- if .Values.model.name }}
{{- fail "router.enabled is true and model.name is set: router mode serves the models under router.modelsDir, so set model.name to \"\"" }}
{{- end }}
{{- if not .Values.router.modelsDir }}
{{- fail "router.enabled requires router.modelsDir" }}
{{- end }}
{{- if and .Values.model.hfToken.existingSecret (not .Values.apiKey.existingSecret) }}
{{- fail "router.enabled with model.hfToken.existingSecret requires apiKey.existingSecret: the router downloads (POST /models) and deletes (DELETE /models) models on request, so without an API key any client that reaches the Service can spend the HuggingFace token" }}
{{- end }}
{{- else }}
{{- if not .Values.model.name }}
{{- fail "set model.name (owner/name) or enable router mode with router.enabled" }}
{{- end }}
{{- if not (regexMatch "^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$" .Values.model.name) }}
{{- fail (printf "model.name %q must be a HuggingFace repository id of the form owner/name" .Values.model.name) }}
{{- end }}
{{- if not (has .Values.model.source (list "hf" "pvc")) }}
{{- fail (printf "model.source must be hf or pvc, got %q" .Values.model.source) }}
{{- end }}
{{- if and .Values.model.revision (ne .Values.model.source "hf") }}
{{- fail "model.revision applies to model.source: hf only" }}
{{- end }}
{{- end }}
{{- $grace := int .Values.server.terminationGracePeriodSeconds }}
{{- if and (gt $grace 0) (le $grace (int .Values.server.shutdownTimeoutSeconds)) }}
{{- fail "server.terminationGracePeriodSeconds must exceed server.shutdownTimeoutSeconds, or the drain is cut by SIGKILL" }}
{{- end }}
{{- $reserved := list "LLAMA_ARG_HOST" "LLAMA_ARG_PORT" "HOME" "MLXCEL_MODELS_DIR" "MLXCEL_CACHE_DIR" "MLXCEL_CACHE_TRUSTED_ROOT" "HF_HOME" "HF_HUB_CACHE" "MLXCEL_SHUTDOWN_TIMEOUT" "LLAMA_API_KEY" "HF_TOKEN" }}
{{- range concat .Values.extraEnv .Values.model.download.extraEnv }}
{{- if has .name $reserved }}
{{- fail (printf "extraEnv sets %s, which the chart sets itself; use the dedicated value instead (a duplicate env name is rejected by server-side apply)" .name) }}
{{- end }}
{{- end }}
{{- if and .Values.metrics.serviceMonitor.enabled (not .Values.metrics.enabled) }}
{{- fail "metrics.serviceMonitor.enabled requires metrics.enabled" }}
{{- end }}
{{- end }}

{{- define "mlxcel.terminationGracePeriodSeconds" -}}
{{- $explicit := int .Values.server.terminationGracePeriodSeconds }}
{{- if gt $explicit 0 }}
{{- $explicit }}
{{- else }}
{{- add (int .Values.server.shutdownTimeoutSeconds) (int .Values.server.terminationGraceExtraSeconds) }}
{{- end }}
{{- end }}

{{/*
Container securityContext shared by every container; not overridable, so no
values combination can add capabilities or root.
*/}}
{{- define "mlxcel.containerSecurityContext" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
runAsNonRoot: true
capabilities:
  drop:
    - ALL
seccompProfile:
  type: RuntimeDefault
{{- end }}

{{/*
Environment shared by the server and the download initContainer. HF_HOME and
HF_HUB_CACHE point into the model volume so the resolver never consults
/cache/.cache/huggingface/hub ahead of /models. The resolver also refuses a
HuggingFace snapshot that another account can write or redirect the lookup to
(#3570), and mlxcel's own download writes /models/<owner>/<name>, not the
HuggingFace cache.
*/}}
{{- define "mlxcel.commonEnv" -}}
- name: HOME
  value: /cache
- name: MLXCEL_MODELS_DIR
  value: /models
- name: MLXCEL_CACHE_DIR
  value: /cache/mlxcel
- name: MLXCEL_CACHE_TRUSTED_ROOT
  value: /cache
- name: HF_HOME
  value: /models/.huggingface
- name: HF_HUB_CACHE
  value: /models/.huggingface/hub
{{- end }}

{{- define "mlxcel.hfTokenEnv" -}}
{{- if .Values.model.hfToken.existingSecret }}
- name: HF_TOKEN
  valueFrom:
    secretKeyRef:
      name: {{ .Values.model.hfToken.existingSecret }}
      key: {{ .Values.model.hfToken.key }}
{{- end }}
{{- end }}

{{- define "mlxcel.modelsClaim" -}}
{{- default (printf "%s-models" (include "mlxcel.fullname" .)) .Values.models.persistence.existingClaim }}
{{- end }}

{{- define "mlxcel.cacheClaim" -}}
{{- default (printf "%s-cache" (include "mlxcel.fullname" .)) .Values.cache.persistence.existingClaim }}
{{- end }}

{{- define "mlxcel.serverArgs" -}}
{{- if .Values.router.enabled }}
- --models-dir
- {{ .Values.router.modelsDir | quote }}
- --models-max
- {{ .Values.router.modelsMax | quote }}
{{- else }}
- --model
- {{ .Values.model.name | quote }}
- --offline
{{- end }}
{{- if .Values.metrics.enabled }}
- --metrics
{{- end }}
{{- range .Values.extraArgs }}
- {{ . | quote }}
{{- end }}
{{- end }}
