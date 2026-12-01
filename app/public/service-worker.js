const CACHE_NAME = "mosquito-classifier-v4";
const SHELL_FILES = ["./", "./index.html"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    Promise.all([
      caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_FILES)),
      self.skipWaiting(),
    ]),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((key) => key.startsWith("mosquito-classifier-") && key !== CACHE_NAME)
          .map((key) => caches.delete(key)),
      );
      await self.clients.claim();
    })(),
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin) {
    return;
  }

  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(request);
      const isNavigation = request.mode === "navigate";
      // El modelo se pide primero a la red (el servidor responde 304 si no cambió)
      // para que reemplazar el .onnx surta efecto; sin conexión se usa la copia en caché.
      const isModel = url.pathname.endsWith(".onnx");
      if (cached && !isNavigation && !isModel) {
        return cached;
      }
      try {
        const response = await fetch(request);
        const isHtmlFallback =
          response.headers.get("content-type")?.includes("text/html") &&
          !isNavigation;
        if (response.ok && !isHtmlFallback) {
          await cache.put(request, response.clone());
        }
        return response;
      } catch (error) {
        if (cached) {
          return cached;
        }
        throw error;
      }
    })(),
  );
});
