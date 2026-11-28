import { modelStrings } from '../features/models/strings';
import { chatStrings } from '../features/chat/strings';
import { settingsStrings } from '../features/settings/strings';
import { activityStrings } from '../features/activity/strings';
import { shellStrings } from '../design-system/strings';

export type Locale = 'en' | 'ko';

export type StringKey = typeof modelStrings[number]['key']
  | typeof chatStrings[number]['key']
  | typeof settingsStrings[number]['key']
  | typeof activityStrings[number]['key']
  | typeof shellStrings[number]['key']
  | 'app.title'
  | 'app.subtitle'
  | 'nav.models'
  | 'nav.chat'
  | 'nav.activity'
  | 'nav.settings'
  | 'nav.gallery'
  | 'nav.primary'
  | 'nav.home'
  | 'toolbar.command'
  | 'toolbar.help'
  | 'toolbar.logout'
  | 'connection.ready'
  | 'connection.offline'
  | 'models.title'
  | 'models.empty.title'
  | 'models.empty.body'
  | 'models.long_name'
  | 'models.unsupported.reason'
  | 'models.load'
  | 'models.unload'
  | 'models.status.ready'
  | 'models.status.unloaded'
  | 'models.status.failed'
  | 'models.delete.confirm.title'
  | 'models.delete.confirm.body'
  | 'models.delete.confirm.token_label'
  | 'models.unload.confirm.body'
  | 'chat.title'
  | 'chat.placeholder'
  | 'chat.streaming.status'
  | 'chat.reasoning'
  | 'chat.tool_call'
  | 'downloads.cancel.confirm.body'
  | 'activity.title'
  | 'activity.progress.indeterminate'
  | 'activity.sse_reset'
  | 'settings.title'
  | 'settings.appearance'
  | 'settings.theme'
  | 'settings.color_scheme'
  | 'settings.material'
  | 'settings.glass_intensity'
  | 'settings.reduce_motion'
  | 'settings.reduce_transparency'
  | 'settings.high_contrast'
  | 'settings.locale'
  | 'settings.partial_success'
  | 'settings.clear_history.confirm.body'
  | 'state.unauthorized.title'
  | 'state.unauthorized.body'
  | 'state.offline.title'
  | 'state.offline.body'
  | 'command.title'
  | 'select.search'
  | 'select.no_options'
  | 'command.search'
  | 'command.no_results'
  | 'command.section.commands'
  | 'command.section.models'
  | 'help.title'
  | 'help.body'
  | 'help.shortcut.command'
  | 'help.shortcut.new_chat'
  | 'help.shortcut.send'
  | 'help.shortcut.escape'
  | 'help.shortcut.navigate'
  | 'help.shortcut.help'
  | 'gallery.title'
  | 'gallery.subtitle'
  | 'gallery.long_cjk'
  | 'common.unavailable'
  | 'common.cancel'
  | 'common.delete'
  | 'common.retry'
  | 'common.enter_key'
  | 'common.add_model'
  | 'common.send'
  | 'adapters.pending.title'
  | 'adapters.pending.body'
  | 'chat.pending.body'
  | 'activity.empty.title'
  | 'activity.empty.body'
  | 'gallery.tab.sections'
  | 'gallery.tab.controls'
  | 'gallery.tab.states'
  | 'gallery.tab.data'
  | 'gallery.controls.title'
  | 'gallery.controls.primary'
  | 'gallery.controls.secondary'
  | 'gallery.controls.danger'
  | 'gallery.controls.busy'
  | 'gallery.field.repo'
  | 'gallery.field.repo_error'
  | 'gallery.progress.measured'
  | 'gallery.select.native'
  | 'gallery.overlays.title'
  | 'gallery.tooltip'
  | 'gallery.dialog.open'
  | 'gallery.states.load_failed'
  | 'gallery.states.load_failed_body'
  | 'gallery.data.title'
  | 'gallery.data.name'
  | 'gallery.data.status'
  | 'gallery.data.rate'
  | 'gallery.data.inspector'
  | 'gallery.sample.reasoning_body'
  | 'gallery.sample.tool_preview'
  | 'common.close'
  | 'settings.theme.mlxcel'
  | 'settings.theme.glass'
  | 'settings.color_scheme.system'
  | 'settings.color_scheme.light'
  | 'settings.color_scheme.dark'
  | 'settings.material.glass'
  | 'settings.material.tinted'
  | 'settings.material.opaque'
  | 'settings.locale.en'
  | 'settings.locale.ko'
  | 'gallery.hover_focus'
  | 'gallery.download'
  | 'toolbar.menu'
  | 'toolbar.loaded.label'
  | 'toolbar.loaded.none'
  | 'toolbar.loaded.unknown'
  | 'toolbar.loaded.count'
  | 'toolbar.loaded.more'
  | 'toolbar.loaded.more_label'
  | 'models.status.loading'
  | 'models.status.draining'
  | 'models.status.unloading'
  | 'settings.browser_only'
  | 'settings.browser_only.body'
  | 'settings.high_contrast.system'
  | 'settings.high_contrast.on'
  | 'settings.high_contrast.off'
  | 'state.schema_mismatch.title'
  | 'state.schema_mismatch.body'
  | 'common.reload'
  | 'route.load_failed.title'
  | 'route.load_failed.body'
  | 'gallery.field.repo_hint'
  | 'gallery.lifecycle.samples'
  | 'gallery.sample.caption'
  | 'gallery.sample.label'
  | 'connection.prompt.title'
  | 'connection.prompt.body'
  | 'connection.prompt.detail'
  | 'connection.footer.connected'
  | 'connection.footer.details'
  | 'connection.footer.instance'
  | 'connection.footer.sequence'
  | 'connection.mode.model_free'
  | 'connection.mode.single_model'
  | 'connection.mode.router_pool'
  | 'connection.mode.unknown'
  | 'connection.snapshot.pending'
  | 'connection.authenticated.title'
  | 'connection.authenticated.body'
  | 'connection.authenticated.detail'
  | 'connection.error.title'
  | 'connection.error.stale'
  | 'connection.error.forbidden'
  | 'connection.error.unauthorized'
  | 'connection.error.generic'
  | 'connection.status.idle'
  | 'connection.status.bootstrapping'
  | 'connection.status.ready'
  | 'connection.status.streaming'
  | 'connection.status.polling'
  | 'connection.status.offline'
  | 'connection.status.stale'
  | 'connection.status.unauthorized'
  | 'connection.status.forbidden'
  | 'connection.status.schema_mismatch'
  | 'connection.status.error'
  | 'auth.login'
  | 'login.token.label'
  | 'login.token.help'
  | 'login.submit'
  | 'login.logout'
  | 'login.error.sample'
  | 'login.error.wrong_key'
  | 'login.error.offline'
  | 'login.error.forbidden'
  | 'login.error.schema'
  | 'login.error.generic'
  | 'gallery.delete_token'
  | 'models.next_profile.body'
  | 'models.next_profile.edit'
  | 'format.unknown'
  | 'format.not_measured'
;

type Entry = { key: StringKey; en: string; ko: string; test_id: string };

export const entries: Entry[] = [
  { key: 'app.title', en: 'mlxcel WebUI', ko: 'mlxcel 웹 UI', test_id: 'app-title' },
  { key: 'app.subtitle', en: 'Local model control plane', ko: '로컬 모델 제어판', test_id: 'app-subtitle' },
  { key: 'nav.models', en: 'Models', ko: '모델', test_id: 'nav-models' },
  { key: 'nav.chat', en: 'Chat', ko: '대화', test_id: 'nav-chat' },
  { key: 'nav.activity', en: 'Activity', ko: '활동', test_id: 'nav-activity' },
  { key: 'nav.settings', en: 'Settings', ko: '설정', test_id: 'nav-settings' },
  { key: 'nav.gallery', en: 'Gallery', ko: '갤러리', test_id: 'nav-gallery' },
  { key: 'nav.primary', en: 'Primary navigation', ko: '주 내비게이션', test_id: 'nav-primary' },
  { key: 'nav.home', en: 'mlxcel home', ko: 'mlxcel 홈', test_id: 'nav-home' },
  { key: 'toolbar.command', en: 'Command', ko: '명령', test_id: 'toolbar-command' },
  { key: 'toolbar.help', en: 'Keyboard help', ko: '키보드 도움말', test_id: 'toolbar-help' },
  { key: 'toolbar.logout', en: 'Clear WebUI session', ko: 'WebUI 세션 지우기', test_id: 'toolbar-logout' },
  { key: 'toolbar.menu', en: 'Open navigation', ko: '내비게이션 열기', test_id: 'toolbar-menu' },
  { key: 'toolbar.loaded.label', en: 'Running models', ko: '실행 중인 모델', test_id: 'toolbar-loaded' },
  { key: 'toolbar.loaded.none', en: 'No running model', ko: '실행 중인 모델 없음', test_id: 'toolbar-loaded-none' },
  { key: 'toolbar.loaded.unknown', en: 'Running models unknown', ko: '실행 중인 모델 알 수 없음', test_id: 'toolbar-loaded-unknown' },
  { key: 'toolbar.loaded.count', en: '{count} running', ko: '{count}개 실행 중', test_id: 'toolbar-loaded-count' },
  { key: 'toolbar.loaded.more', en: '+{count}', ko: '+{count}', test_id: 'toolbar-loaded-more' },
  { key: 'toolbar.loaded.more_label', en: '+{count}, show all running models', ko: '+{count}, 실행 중인 모델 모두 보기', test_id: 'toolbar-loaded-more-label' },
  { key: 'connection.ready', en: 'Shell loaded; local API not connected', ko: '셸 로드됨; 로컬 API 미연결', test_id: 'connection-ready' },
  { key: 'connection.offline', en: 'Server connection is offline', ko: '서버 연결이 오프라인입니다', test_id: 'connection-offline' },
  { key: 'connection.prompt.title', en: 'Connect to the local WebUI API', ko: '로컬 WebUI API에 연결하세요', test_id: 'connection-prompt-title' },
  { key: 'connection.prompt.body', en: 'The shell is loaded, but catalog, chat and activity data wait for the authenticated local server connection.', ko: '셸은 로드되었지만 카탈로그, 대화, 활동 데이터는 인증된 로컬 서버 연결을 기다립니다.', test_id: 'connection-prompt-body' },
  { key: 'connection.prompt.detail', en: 'Start mlxcel-server with --webui, enter the terminal session key when prompted, then refresh this view.', ko: 'mlxcel-server를 --webui로 시작하고, 요청되면 터미널 세션 키를 입력한 뒤 이 화면을 새로고침하세요.', test_id: 'connection-prompt-detail' },
  { key: 'connection.footer.connected', en: '{mode} · {status} · v{version}', ko: '{mode} · {status} · v{version}', test_id: 'connection-footer-connected' },
  { key: 'connection.footer.details', en: 'Connection details', ko: '연결 세부 정보', test_id: 'connection-footer-details' },
  { key: 'connection.footer.instance', en: 'Server instance: {id}', ko: '서버 인스턴스: {id}', test_id: 'connection-footer-instance' },
  { key: 'connection.footer.sequence', en: 'Event sequence: {sequence}', ko: '이벤트 순번: {sequence}', test_id: 'connection-footer-sequence' },
  { key: 'connection.mode.model_free', en: 'Multi-model, no models', ko: '다중 모델, 등록된 모델 없음', test_id: 'connection-mode-model-free' },
  { key: 'connection.mode.single_model', en: 'Single model', ko: '단일 모델', test_id: 'connection-mode-single-model' },
  { key: 'connection.mode.router_pool', en: 'Multi-model', ko: '다중 모델', test_id: 'connection-mode-router-pool' },
  { key: 'connection.mode.unknown', en: 'Server', ko: '서버', test_id: 'connection-mode-unknown' },
  { key: 'connection.snapshot.pending', en: 'pending', ko: '대기 중', test_id: 'connection-snapshot-pending' },
  { key: 'connection.authenticated.title', en: 'Authenticated local API session', ko: '인증된 로컬 API 세션', test_id: 'connection-authenticated-title' },
  { key: 'connection.authenticated.body', en: 'This route is connected to the shared provider. Browsing does not load models or start inference; load, unload and chat actions remain explicit.', ko: '이 경로는 공유 provider에 연결되어 있습니다. 탐색만으로 모델을 로드하거나 추론을 시작하지 않으며, 로드·언로드·대화 동작은 명시적으로 실행됩니다.', test_id: 'connection-authenticated-body' },
  { key: 'connection.authenticated.detail', en: 'Backend {mode}; build {version}; state {status}; catalog {count}; operations {operations}; snapshot {sequence}.', ko: '백엔드 {mode}; 빌드 {version}; 상태 {status}; 카탈로그 {count}; 작업 {operations}; 스냅샷 {sequence}.', test_id: 'connection-authenticated-detail' },
  { key: 'connection.error.title', en: 'Provider connection needs attention', ko: 'Provider 연결 확인 필요', test_id: 'connection-error-title' },
  { key: 'connection.error.stale', en: 'The server snapshot changed; retry to take a fresh catalog and operation snapshot before continuing.', ko: '서버 스냅샷이 바뀌었습니다. 계속하기 전에 다시 시도해 새 카탈로그와 작업 스냅샷을 가져오세요.', test_id: 'connection-error-stale' },
  { key: 'connection.error.forbidden', en: 'The authenticated session is not allowed to access this UI endpoint.', ko: '인증된 세션이 이 UI 엔드포인트에 접근할 수 없습니다.', test_id: 'connection-error-forbidden' },
  { key: 'connection.error.unauthorized', en: 'The server rejected the current session key. Sign in again with the latest terminal key.', ko: '서버가 현재 세션 키를 거부했습니다. 터미널에 표시된 최신 키로 다시 로그인하세요.', test_id: 'connection-error-unauthorized' },
  { key: 'connection.error.generic', en: 'Retry the shared provider snapshot before issuing any model control action.', ko: '모델 제어 동작을 실행하기 전에 공유 provider 스냅샷을 다시 가져오세요.', test_id: 'connection-error-generic' },
  { key: 'connection.status.idle', en: 'idle', ko: '대기', test_id: 'connection-status-idle' },
  { key: 'connection.status.bootstrapping', en: 'bootstrapping', ko: '부트스트랩', test_id: 'connection-status-bootstrapping' },
  { key: 'connection.status.ready', en: 'ready', ko: '준비', test_id: 'connection-status-ready' },
  { key: 'connection.status.streaming', en: 'streaming', ko: '스트리밍', test_id: 'connection-status-streaming' },
  { key: 'connection.status.polling', en: 'polling', ko: '폴링', test_id: 'connection-status-polling' },
  { key: 'connection.status.offline', en: 'offline', ko: '오프라인', test_id: 'connection-status-offline' },
  { key: 'connection.status.stale', en: 'stale', ko: '낡음', test_id: 'connection-status-stale' },
  { key: 'connection.status.unauthorized', en: 'unauthorized', ko: '인증 실패', test_id: 'connection-status-unauthorized' },
  { key: 'connection.status.forbidden', en: 'forbidden', ko: '거부됨', test_id: 'connection-status-forbidden' },
  { key: 'connection.status.schema_mismatch', en: 'schema mismatch', ko: '스키마 불일치', test_id: 'connection-status-schema-mismatch' },
  { key: 'connection.status.error', en: 'error', ko: '오류', test_id: 'connection-status-error' },
  { key: 'auth.login', en: 'WebUI session login', ko: 'WebUI 세션 로그인', test_id: 'auth-login' },
  { key: 'models.title', en: 'Model library', ko: '모델 라이브러리', test_id: 'models-title' },
  { key: 'models.empty.title', en: 'No local models yet', ko: '아직 로컬 모델이 없습니다', test_id: 'models-empty-title' },
  { key: 'models.empty.body', en: 'Browse, download, and load models explicitly. The shell never autoloads a checkpoint.', ko: '모델을 명시적으로 탐색, 다운로드, 로드하세요. 셸은 체크포인트를 자동 로드하지 않습니다.', test_id: 'models-empty-body' },
  { key: 'models.long_name', en: 'Qwen3-Very-Long-Local-Checkpoint-Name-With-Mixed-English-and-한국어-모델-이름', ko: 'Qwen3-Very-Long-Local-Checkpoint-Name-With-Mixed-English-and-한국어-모델-이름', test_id: 'models-long-name' },
  { key: 'models.unsupported.reason', en: 'Vision input is unavailable for this backend; chat remains text-only.', ko: '이 백엔드에서는 비전 입력을 사용할 수 없어 대화는 텍스트 전용입니다.', test_id: 'models-unsupported-reason' },
  { key: 'models.load', en: 'Load', ko: '로드', test_id: 'models-load' },
  { key: 'models.unload', en: 'Unload', ko: '언로드', test_id: 'models-unload' },
  { key: 'models.status.ready', en: 'Ready', ko: '준비됨', test_id: 'models-status-ready' },
  { key: 'models.status.unloaded', en: 'Unloaded', ko: '언로드됨', test_id: 'models-status-unloaded' },
  { key: 'models.status.failed', en: 'Failed', ko: '실패', test_id: 'models-status-failed' },
  { key: 'models.status.loading', en: 'Loading', ko: '로드 중', test_id: 'models-status-loading' },
  { key: 'models.status.draining', en: 'Draining', ko: 'drain 중', test_id: 'models-status-draining' },
  { key: 'models.status.unloading', en: 'Unloading', ko: '언로드 중', test_id: 'models-status-unloading' },
  { key: 'models.delete.confirm.title', en: 'Delete model from cache?', ko: '캐시에서 모델을 삭제할까요?', test_id: 'dialog-delete-model-title' },
  { key: 'models.delete.confirm.body', en: 'Delete {model} from the managed cache. Loaded or non-cache models cannot be deleted.', ko: '관리 캐시에서 {model} 모델을 삭제합니다. 로드 중이거나 캐시 모델이 아니면 삭제할 수 없습니다.', test_id: 'dialog-delete-model-body' },
  { key: 'models.delete.confirm.token_label', en: 'Type DELETE to confirm', ko: '확인하려면 DELETE를 입력하세요', test_id: 'dialog-delete-model-token' },
  { key: 'models.unload.confirm.body', en: 'Unload {model} after active requests drain; browser tabs will keep their selected model.', ko: '활성 요청이 비워진 뒤 {model} 모델을 언로드합니다. 브라우저 탭의 선택 모델은 유지됩니다.', test_id: 'dialog-unload-model-body' },
  { key: 'chat.title', en: 'Chat', ko: '대화', test_id: 'chat-title' },
  { key: 'chat.placeholder', en: 'Type a message; IME composition is preserved.', ko: '메시지를 입력하세요. IME 조합은 보존됩니다.', test_id: 'chat-placeholder' },
  { key: 'chat.streaming.status', en: 'Streaming tokens from the selected ready model.', ko: '선택한 준비 모델에서 토큰을 스트리밍 중입니다.', test_id: 'chat-streaming-status' },
  { key: 'chat.reasoning', en: 'Reasoning', ko: '추론', test_id: 'chat-reasoning' },
  { key: 'chat.tool_call', en: 'Tool call preview', ko: '도구 호출 미리보기', test_id: 'chat-tool-call' },
  { key: 'downloads.cancel.confirm.body', en: 'Cancel this download only after the server acknowledges worker shutdown.', ko: '서버가 작업자 중지를 확인한 뒤에만 이 다운로드를 취소합니다.', test_id: 'dialog-cancel-download-body' },
  { key: 'activity.title', en: 'Activity', ko: '활동', test_id: 'activity-title' },
  { key: 'activity.progress.indeterminate', en: 'Downloaded {bytes}; total size is not known yet.', ko: '{bytes} 다운로드됨; 전체 크기는 아직 알 수 없습니다.', test_id: 'activity-progress-indeterminate' },
  { key: 'activity.sse_reset', en: 'Event stream reset; take a fresh snapshot before resuming updates.', ko: '이벤트 스트림이 재설정되었습니다. 업데이트를 재개하기 전에 새 스냅샷을 가져오세요.', test_id: 'activity-sse-reset' },
  { key: 'settings.title', en: 'Settings', ko: '설정', test_id: 'settings-title' },
  { key: 'settings.appearance', en: 'Appearance preferences', ko: '화면 표시 설정', test_id: 'settings-appearance' },
  { key: 'settings.theme', en: 'Theme', ko: '테마', test_id: 'settings-theme' },
  { key: 'settings.color_scheme', en: 'Color scheme', ko: '색상 모드', test_id: 'settings-color-scheme' },
  { key: 'settings.material', en: 'Material', ko: '재질', test_id: 'settings-material' },
  { key: 'settings.glass_intensity', en: 'Glass intensity', ko: '글래스 강도', test_id: 'settings-glass-intensity' },
  { key: 'settings.reduce_motion', en: 'Reduce motion', ko: '동작 줄이기', test_id: 'settings-reduce-motion' },
  { key: 'settings.reduce_transparency', en: 'Reduce transparency', ko: '투명도 줄이기', test_id: 'settings-reduce-transparency' },
  { key: 'settings.high_contrast', en: 'High contrast', ko: '고대비', test_id: 'settings-high-contrast' },
  { key: 'settings.locale', en: 'Language', ko: '언어', test_id: 'settings-locale' },
  { key: 'settings.partial_success', en: 'Some settings changed; fields controlled by CLI or the loaded worker were left unchanged.', ko: '일부 설정만 변경되었습니다. CLI 또는 로드된 워커가 제어하는 필드는 변경되지 않았습니다.', test_id: 'settings-partial-success' },
  { key: 'settings.browser_only', en: 'Browser appearance only', ko: '브라우저 표시 설정 전용', test_id: 'settings-browser-only' },
  { key: 'settings.browser_only.body', en: 'These preferences stay in this browser and do not claim server or worker settings changed.', ko: '이 설정은 이 브라우저에만 남으며 서버나 워커 설정 변경을 의미하지 않습니다.', test_id: 'settings-browser-only-body' },
  { key: 'settings.clear_history.confirm.body', en: 'Clear only the explicit local browser history store; API keys are never persisted there.', ko: '명시적으로 켠 로컬 브라우저 기록 저장소만 지웁니다. API 키는 그곳에 저장하지 않습니다.', test_id: 'dialog-clear-history-body' },
  { key: 'state.unauthorized.title', en: 'Authentication required', ko: '인증이 필요합니다', test_id: 'state-unauthorized-title' },
  { key: 'state.unauthorized.body', en: 'Enter the session key printed by the local server terminal.', ko: '로컬 서버 터미널에 한 번 표시된 세션 키를 입력하세요.', test_id: 'state-unauthorized-body' },
  { key: 'state.offline.title', en: 'Server offline', ko: '서버 오프라인', test_id: 'state-offline-title' },
  { key: 'state.offline.body', en: 'The shell is available, but model data waits for the local API.', ko: '셸은 사용할 수 있지만 모델 데이터는 로컬 API를 기다립니다.', test_id: 'state-offline-body' },
  { key: 'state.schema_mismatch.title', en: 'UI schema mismatch', ko: 'UI 스키마 불일치', test_id: 'state-schema-mismatch-title' },
  { key: 'state.schema_mismatch.body', en: 'The shell loaded, but the server reports a different UI API schema version; refresh after updating the bundle or server.', ko: '셸은 로드되었지만 서버가 다른 UI API 스키마 버전을 보고했습니다. 번들이나 서버를 업데이트한 뒤 새로고침하세요.', test_id: 'state-schema-mismatch-body' },
  { key: 'command.title', en: 'Command palette', ko: '명령 팔레트', test_id: 'command-title' },
  { key: 'select.search', en: 'Search options', ko: '옵션 검색', test_id: 'select-search' },
  { key: 'select.no_options', en: 'No matching options.', ko: '일치하는 옵션이 없습니다.', test_id: 'select-no-options' },
  { key: 'command.search', en: 'Search commands and models', ko: '명령과 모델 검색', test_id: 'command-search' },
  { key: 'command.no_results', en: 'No commands or models match this search.', ko: '검색과 일치하는 명령이나 모델이 없습니다.', test_id: 'command-no-results' },
  { key: 'command.section.commands', en: 'Commands', ko: '명령', test_id: 'command-section-commands' },
  { key: 'command.section.models', en: 'Models', ko: '모델', test_id: 'command-section-models' },
  { key: 'help.title', en: 'Keyboard shortcuts', ko: '키보드 단축키', test_id: 'help-title' },
  { key: 'help.body', en: 'Shortcuts do not fire while you type in a field, inside an open dialog (Esc still closes it) or during IME composition. Cmd/Ctrl+N and Cmd/Ctrl+Enter also work in the chat message field. Brackets move navigation only while the sidebar has focus.', ko: '입력란에 입력하는 중, 열린 다이얼로그 안(Esc로 닫기는 가능), IME 조합 중에는 단축키가 동작하지 않습니다. Cmd/Ctrl+N과 Cmd/Ctrl+Enter는 대화 메시지 입력란에서도 동작합니다. 대괄호는 사이드바에 포커스가 있을 때만 내비게이션을 이동합니다.', test_id: 'help-body' },
  { key: 'help.shortcut.command', en: 'Open the command palette', ko: '명령 팔레트 열기', test_id: 'help-shortcut-command' },
  { key: 'help.shortcut.new_chat', en: 'Start a new conversation', ko: '새 대화 시작', test_id: 'help-shortcut-new-chat' },
  { key: 'help.shortcut.send', en: 'Send the message from the composer', ko: '입력 중인 메시지 보내기', test_id: 'help-shortcut-send' },
  { key: 'help.shortcut.escape', en: 'Close the open dialog or navigation', ko: '열린 다이얼로그나 내비게이션 닫기', test_id: 'help-shortcut-escape' },
  { key: 'help.shortcut.navigate', en: 'Move primary navigation while the sidebar has focus', ko: '사이드바에 포커스가 있을 때 주 내비게이션 이동', test_id: 'help-shortcut-navigate' },
  { key: 'help.shortcut.help', en: 'Show keyboard shortcuts', ko: '키보드 단축키 보기', test_id: 'help-shortcut-help' },
  { key: 'gallery.title', en: 'Design system gallery', ko: '디자인 시스템 갤러리', test_id: 'gallery-title' },
  { key: 'gallery.subtitle', en: 'Shared tokens, controls, states, and viewport fixtures for page implementers.', ko: '페이지 구현자를 위한 공유 토큰, 컨트롤, 상태, 뷰포트 픽스처입니다.', test_id: 'gallery-subtitle' },
  { key: 'gallery.long_cjk', en: 'Long English and 한국어 labels truncate with accessible full labels.', ko: '긴 English 및 한국어 레이블은 접근 가능한 전체 레이블을 유지하며 줄임표 처리됩니다.', test_id: 'gallery-long-cjk' },

  { key: 'common.unavailable', en: 'Unavailable until server adapters connect', ko: '서버 어댑터 연결 전에는 사용할 수 없습니다', test_id: 'common-unavailable' },
  { key: 'common.cancel', en: 'Cancel', ko: '취소', test_id: 'common-cancel' },
  { key: 'common.delete', en: 'Delete', ko: '삭제', test_id: 'common-delete' },
  { key: 'common.retry', en: 'Retry', ko: '다시 시도', test_id: 'common-retry' },
  { key: 'common.reload', en: 'Reload', ko: '새로고침', test_id: 'common-reload' },
  { key: 'route.load_failed.title', en: 'This screen could not be loaded', ko: '이 화면을 불러오지 못했습니다', test_id: 'route-load-failed-title' },
  { key: 'route.load_failed.body', en: 'The server did not deliver the code for this screen. Reload the page once the server is reachable; you will need to enter the session key again.', ko: '서버가 이 화면의 코드를 보내지 못했습니다. 서버에 연결되면 페이지를 새로고침하세요. 세션 키를 다시 입력해야 합니다.', test_id: 'route-load-failed-body' },
  { key: 'common.enter_key', en: 'Enter key', ko: '키 입력', test_id: 'common-enter-key' },
  { key: 'common.add_model', en: 'Add model', ko: '모델 추가', test_id: 'common-add-model' },
  { key: 'common.send', en: 'Send', ko: '보내기', test_id: 'common-send' },
  { key: 'adapters.pending.title', en: 'Local API is not connected yet', ko: '로컬 API가 아직 연결되지 않았습니다', test_id: 'adapters-pending-title' },
  { key: 'adapters.pending.body', en: 'This route shows the production shell only. Catalog, lifecycle, and runtime data will come from the shared typed client in the integration wave.', ko: '이 경로는 프로덕션 셸만 보여줍니다. 카탈로그, 수명주기, 런타임 데이터는 통합 웨이브의 공유 typed client에서 제공됩니다.', test_id: 'adapters-pending-body' },
  { key: 'chat.pending.body', en: 'Chat controls stay disabled until an authenticated ready model is selected by the shared state provider.', ko: '공유 상태 provider가 인증된 준비 모델을 선택하기 전까지 대화 컨트롤은 비활성화됩니다.', test_id: 'chat-pending-body' },
  { key: 'activity.empty.title', en: 'No active operations', ko: '활성 작업 없음', test_id: 'activity-empty-title' },
  { key: 'activity.empty.body', en: 'Loads, downloads, drains and SSE resets appear here after the lifecycle adapter connects.', ko: '수명주기 어댑터가 연결된 뒤 로드, 다운로드, drain, SSE reset이 여기에 표시됩니다.', test_id: 'activity-empty-body' },
  { key: 'gallery.tab.sections', en: 'Gallery sections', ko: '갤러리 섹션', test_id: 'gallery-tab-sections' },
  { key: 'gallery.tab.controls', en: 'Controls', ko: '컨트롤', test_id: 'gallery-tab-controls' },
  { key: 'gallery.tab.states', en: 'States', ko: '상태', test_id: 'gallery-tab-states' },
  { key: 'gallery.tab.data', en: 'Data display', ko: '데이터 표시', test_id: 'gallery-tab-data' },
  { key: 'gallery.controls.title', en: 'Buttons and fields', ko: '버튼과 필드', test_id: 'gallery-controls-title' },
  { key: 'gallery.controls.primary', en: 'Primary', ko: '기본', test_id: 'gallery-controls-primary' },
  { key: 'gallery.controls.secondary', en: 'Secondary', ko: '보조', test_id: 'gallery-controls-secondary' },
  { key: 'gallery.controls.danger', en: 'Danger', ko: '위험', test_id: 'gallery-controls-danger' },
  { key: 'gallery.controls.busy', en: 'Busy', ko: '진행 중', test_id: 'gallery-controls-busy' },
  { key: 'gallery.field.repo', en: 'Repository ID', ko: '저장소 ID', test_id: 'gallery-field-repo' },
  { key: 'gallery.field.repo_error', en: 'Use owner/name without a URL.', ko: 'URL 없이 owner/name 형식을 사용하세요.', test_id: 'gallery-field-repo-error' },
  { key: 'gallery.field.repo_hint', en: 'Sample only; downloads require the later lifecycle adapter.', ko: '샘플 전용입니다. 다운로드는 후속 수명주기 어댑터가 필요합니다.', test_id: 'gallery-field-repo-hint' },
  { key: 'gallery.progress.measured', en: 'Sample download progress', ko: '예시 다운로드 진행률', test_id: 'gallery-progress-measured' },
  { key: 'gallery.select.native', en: 'Shared select combobox', ko: '공통 선택 콤보박스', test_id: 'gallery-select-native' },
  { key: 'gallery.overlays.title', en: 'Overlays', ko: '오버레이', test_id: 'gallery-overlays-title' },
  { key: 'gallery.tooltip', en: 'Tooltips are descriptive only', ko: '툴팁은 설명 전용입니다', test_id: 'gallery-tooltip' },
  { key: 'gallery.dialog.open', en: 'Open dialog', ko: '다이얼로그 열기', test_id: 'gallery-dialog-open' },
  { key: 'gallery.states.load_failed', en: 'Load failed', ko: '로드 실패', test_id: 'gallery-states-load-failed' },
  { key: 'gallery.states.load_failed_body', en: 'The worker exited before becoming ready; retry after checking logs.', ko: '워커가 준비되기 전에 종료되었습니다. 로그 확인 후 다시 시도하세요.', test_id: 'gallery-states-load-failed-body' },
  { key: 'gallery.data.title', en: 'Model rows', ko: '모델 행', test_id: 'gallery-data-title' },
  { key: 'gallery.data.name', en: 'Name', ko: '이름', test_id: 'gallery-data-name' },
  { key: 'gallery.data.status', en: 'Status', ko: '상태', test_id: 'gallery-data-status' },
  { key: 'gallery.data.rate', en: 'Rate', ko: '속도', test_id: 'gallery-data-rate' },
  { key: 'gallery.data.inspector', en: 'Inspector', ko: '인스펙터', test_id: 'gallery-data-inspector' },
  { key: 'gallery.sample.reasoning_body', en: 'Reasoning text is visually separated from answer content.', ko: '추론 텍스트는 답변 본문과 시각적으로 분리됩니다.', test_id: 'gallery-sample-reasoning-body' },
  { key: 'gallery.sample.tool_preview', en: '{ "tool": "display_only" }', ko: '{ "tool": "표시_전용" }', test_id: 'gallery-sample-tool-preview' },

  { key: 'common.close', en: 'Close', ko: '닫기', test_id: 'common-close' },
  { key: 'settings.theme.mlxcel', en: 'Standard', ko: '표준', test_id: 'settings-theme-mlxcel' },
  { key: 'settings.theme.glass', en: 'Glass', ko: '글래스', test_id: 'settings-theme-glass' },
  { key: 'settings.color_scheme.system', en: 'System', ko: '시스템', test_id: 'settings-color-scheme-system' },
  { key: 'settings.color_scheme.light', en: 'Light', ko: '라이트', test_id: 'settings-color-scheme-light' },
  { key: 'settings.color_scheme.dark', en: 'Dark', ko: '다크', test_id: 'settings-color-scheme-dark' },
  { key: 'settings.material.glass', en: 'Glass', ko: '글래스', test_id: 'settings-material-glass' },
  { key: 'settings.material.tinted', en: 'Tinted', ko: '틴트', test_id: 'settings-material-tinted' },
  { key: 'settings.material.opaque', en: 'Opaque', ko: '불투명', test_id: 'settings-material-opaque' },
  { key: 'settings.locale.en', en: 'English', ko: '영어', test_id: 'settings-locale-en' },
  { key: 'settings.locale.ko', en: 'Korean', ko: '한국어', test_id: 'settings-locale-ko' },
  { key: 'settings.high_contrast.system', en: 'Follow system', ko: '시스템 따르기', test_id: 'settings-high-contrast-system' },
  { key: 'settings.high_contrast.on', en: 'On', ko: '켬', test_id: 'settings-high-contrast-on' },
  { key: 'settings.high_contrast.off', en: 'Off', ko: '끔', test_id: 'settings-high-contrast-off' },
  { key: 'gallery.hover_focus', en: 'Hover or focus', ko: '호버 또는 포커스', test_id: 'gallery-hover-focus' },
  { key: 'gallery.download', en: 'Download', ko: '다운로드', test_id: 'gallery-download' },
  { key: 'gallery.lifecycle.samples', en: 'Lifecycle sample badges', ko: '수명주기 샘플 배지', test_id: 'gallery-lifecycle-samples' },
  { key: 'gallery.sample.caption', en: 'Sample model table', ko: '샘플 모델 표', test_id: 'gallery-sample-caption' },
  { key: 'gallery.sample.label', en: 'Sample fixture', ko: '샘플 픽스처', test_id: 'gallery-sample-label' },
  { key: 'login.token.label', en: 'Session key', ko: '세션 키', test_id: 'login-token-label' },
  { key: 'login.token.help', en: 'Use the key printed once by the local server. It stays in memory only.', ko: '로컬 서버가 한 번 출력한 키를 사용하세요. 키는 메모리에만 유지됩니다.', test_id: 'login-token-help' },
  { key: 'login.submit', en: 'Connect', ko: '연결', test_id: 'login-submit' },
  { key: 'login.logout', en: 'Clear key', ko: '키 지우기', test_id: 'login-logout' },
  { key: 'login.error.sample', en: 'Sample error: the key was not accepted by the local API.', ko: '샘플 오류: 로컬 API가 키를 허용하지 않았습니다.', test_id: 'login-error-sample' },
  { key: 'login.error.wrong_key', en: 'The session key was rejected. Copy the latest key printed by the local server terminal.', ko: '세션 키가 거부되었습니다. 로컬 서버 터미널에 표시된 최신 키를 복사하세요.', test_id: 'login-error-wrong-key' },
  { key: 'login.error.offline', en: 'Could not reach the local WebUI API. Check that mlxcel-server is still running with --webui.', ko: '로컬 WebUI API에 연결할 수 없습니다. mlxcel-server가 --webui로 계속 실행 중인지 확인하세요.', test_id: 'login-error-offline' },
  { key: 'login.error.forbidden', en: 'The key authenticated, but this UI endpoint is forbidden for the current server session.', ko: '키 인증은 되었지만 현재 서버 세션에서 이 UI 엔드포인트가 금지되어 있습니다.', test_id: 'login-error-forbidden' },
  { key: 'login.error.schema', en: 'The server response does not match this bundled UI schema. Reload after updating the server or bundle.', ko: '서버 응답이 번들된 UI 스키마와 일치하지 않습니다. 서버나 번들을 업데이트한 뒤 새로고침하세요.', test_id: 'login-error-schema' },
  { key: 'login.error.generic', en: 'The local API could not complete authentication. Retry with the latest terminal key.', ko: '로컬 API 인증을 완료할 수 없습니다. 터미널에 표시된 최신 키로 다시 시도하세요.', test_id: 'login-error-generic' },
  { key: 'gallery.delete_token', en: 'DELETE', ko: 'DELETE', test_id: 'gallery-delete-token' },
  { key: 'models.next_profile.body', en: 'Pending browser profile; not applied yet. Explicit CLI/environment settings take precedence. Read effective values after loading.', ko: '대기 중인 브라우저 프로필이며 아직 적용되지 않았습니다. 명시적 CLI/환경 설정이 우선합니다. 실제 값은 로드 후 확인하세요.', test_id: 'models-next-profile-body' },
  { key: 'models.next_profile.edit', en: 'Edit profile', ko: '프로필 편집', test_id: 'models-next-profile-edit' },
  { key: 'format.unknown', en: 'unknown', ko: '알 수 없음', test_id: 'format-unknown' },
  { key: 'format.not_measured', en: 'not yet measured', ko: '아직 측정되지 않음', test_id: 'format-not-measured' },
  ...modelStrings,
  ...chatStrings,
  ...settingsStrings,
  ...activityStrings,
  // Widened first: one more literal tuple in this array is more than the checker can unify.
  ...(shellStrings as ReadonlyArray<Entry>),
];

const table = new Map(entries.map((entry) => [entry.key, entry]));

export function t(locale: Locale, key: StringKey, values: Record<string, string> = {}): string {
  const entry = table.get(key);
  if (!entry) return key;
  return entry[locale].replace(/\{(\w+)\}/g, (_, name: string) => Object.hasOwn(values, name) ? values[name] : `{${name}}`);
}

export function testId(key: StringKey): string {
  return table.get(key)?.test_id ?? key.replaceAll('.', '-');
}
