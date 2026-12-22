(() => {
  const field = (id) => document.getElementById(id);
  const api = field('edge-url');
  const camera = field('edge-camera');
  const status = field('edge-status');
  const cameras = field('edge-cameras');
  const history = field('edge-history');
  const defaultUrl = new URL(window.location.href);
  defaultUrl.port = '7862';
  api.value = defaultUrl.origin;

  async function call(path, params = {}, options = {}) {
    const url = new URL(path, api.value);
    url.search = new URLSearchParams(params);
    const key = field('edge-key').value;
    const response = await fetch(url, {
      ...options,
      headers: key ? { 'X-API-Key': key } : {},
    });
    if (!response.ok) throw new Error(`ALPR API returned HTTP ${response.status}`);
    return response.json();
  }

  async function refresh() {
    const filter = camera.value.trim() ? { camera_id: camera.value.trim() } : {};
    const [cameraData, historyData] = await Promise.all([call('/cameras'), call('/history', filter)]);
    cameras.replaceChildren(...cameraData.sessions.map((session) => {
      const option = document.createElement('option');
      option.value = session.camera_id;
      return option;
    }));
    history.replaceChildren(...historyData.events.map((event) => {
      const row = document.createElement('li');
      const plate = event.confirmed_plate || event.license_plate;
      row.textContent = [event.camera_id, `#${event.track_id}`, event.vehicle_type,
        plate && plate !== 'nan' ? plate : 'Plate unreadable', event.source].filter(Boolean).join(' · ');
      return row;
    }));
    return `${cameraData.active_cameras} active cameras · ${historyData.count} recent events`;
  }

  async function perform(action) {
    try {
      status.textContent = 'Loading…';
      status.textContent = await action();
    } catch (error) {
      status.textContent = error.message;
    }
  }

  async function submitFrame(useVlm) {
    const file = field('edge-frame').files[0];
    if (!file) throw new Error('Select a frame or plate crop first.');
    const body = new FormData();
    body.append('file', file);
    const result = await call(useVlm ? '/predict/vlm-plate' : '/predict/frame',
      { camera_id: camera.value.trim() || 'default' }, { method: 'POST', body });
    const historyStatus = await refresh();
    return useVlm
      ? `${result.parsed?.license_plate || 'Plate unreadable'} · ${historyStatus}`
      : `${result.detections.length} detections · ${historyStatus}`;
  }

  field('history-form').addEventListener('submit', (event) => {
    event.preventDefault();
    perform(refresh);
  });
  field('edge-predict').addEventListener('click', () => perform(() => submitFrame(false)));
  field('edge-vlm').addEventListener('click', () => perform(() => submitFrame(true)));
})();
