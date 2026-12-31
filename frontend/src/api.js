// เรียก FastAPI (python/server.py)
async function get(path, params = {}) {
  const response = await fetch(`${path}?${new URLSearchParams(params)}`);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "server_error");
  }
  return response;
}

export const getStatus = async () => (await get("/api/status")).json();
export const getRandom = async () => (await get("/api/random")).json();
export const predict = async (file) => (await get("/api/predict", { file })).json();
export const scoreCam = async (file, label, layer) =>
  URL.createObjectURL(await (await get("/api/score-cam", { file, label, layer })).blob());

export const imageUrl = (file) => "/image/" + encodeURIComponent(file);
export const pct = (v) => (v == null ? "–" : (v * 100).toFixed(1) + "%");
