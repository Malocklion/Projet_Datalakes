import fs from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { dataDir, readJson } from "../scripts/lib.js";

const port = Number(process.env.PORT ?? 8000);

function sendJson(res, status, body) {
  res.writeHead(status, { "content-type": "application/json; charset=utf-8" });
  res.end(JSON.stringify(body, null, 2));
}

async function listTables(zone) {
  const dir = path.join(dataDir, zone);

  try {
    const files = await fs.readdir(dir);
    return files.filter((file) => file.endsWith(".json")).sort();
  } catch {
    return [];
  }
}

async function readZone(zone, table) {
  if (!table) {
    return { zone, tables: await listTables(zone) };
  }

  return readJson(path.join(dataDir, zone, `${table}.json`));
}

async function handleRequest(req, res) {
  const url = new URL(req.url, `http://${req.headers.host}`);
  const table = url.searchParams.get("table");

  if (url.pathname === "/health") {
    return sendJson(res, 200, { status: "ok" });
  }

  if (url.pathname === "/raw") {
    return sendJson(res, 200, await readJson(path.join(dataDir, "raw", "manifest.json")));
  }

  if (url.pathname === "/staging") {
    return sendJson(res, 200, await readZone("staging", table));
  }

  if (url.pathname === "/curated") {
    return sendJson(res, 200, await readZone("curated", table));
  }

  if (url.pathname === "/stats") {
    const overview = await readJson(path.join(dataDir, "curated", "overview.json"));
    const peakHours = await readJson(path.join(dataDir, "curated", "peak_hours.json"));
    const serviceByMode = await readJson(path.join(dataDir, "curated", "service_by_mode.json"));

    return sendJson(res, 200, {
      overview,
      peak_hour: [...peakHours].sort((a, b) => b.passages - a.passages)[0] ?? null,
      modes: serviceByMode
    });
  }

  return sendJson(res, 404, {
    error: "Endpoint inconnu",
    endpoints: ["/health", "/raw", "/staging", "/curated", "/stats"]
  });
}

const server = http.createServer(async (req, res) => {
  try {
    await handleRequest(req, res);
  } catch (error) {
    sendJson(res, 500, { error: error.message });
  }
});

server.listen(port, () => {
  console.log(`API: http://localhost:${port}`);
});
