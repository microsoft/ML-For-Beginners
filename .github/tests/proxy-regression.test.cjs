'use strict';

const assert = require('node:assert/strict');
const http = require('node:http');
const { Socket } = require('node:net');
const { createRequire } = require('node:module');
const path = require('node:path');
const { once } = require('node:events');
const test = require('node:test');

const quizRoot = process.env.QUIZ_ROOT;
assert.ok(quizRoot && path.isAbsolute(quizRoot), 'QUIZ_ROOT must identify the checked-out quiz app');
const quizRequire = createRequire(path.join(quizRoot, 'package.json'));
const devServerRequire = createRequire(quizRequire.resolve('webpack-dev-server/package.json'));
const proxyInfo = devServerRequire('http-proxy-middleware/package.json');
const { createProxyMiddleware, fixRequestBody } = devServerRequire('http-proxy-middleware');
const express = devServerRequire('express');
const WebSocket = devServerRequire('ws');

assert.equal(proxyInfo.version, '2.0.12', 'Test the proxy version resolved by webpack-dev-server');

function fakeProxyRequest(contentType) {
  const headers = {};
  const writes = [];
  return {
    headers,
    writes,
    getHeader: (name) => name.toLowerCase() === 'content-type' ? contentType : headers[name],
    setHeader: (name, value) => { headers[name] = value; },
    write: (data) => { writes.push(data); },
  };
}

function listen(server) {
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      resolve(server.address().port);
    });
  });
}

function close(server) {
  return new Promise((resolve, reject) => {
    server.close((error) => error ? reject(error) : resolve());
    server.closeAllConnections?.();
  });
}

function post(port, pathname, chunks, headers = {}) {
  return new Promise((resolve, reject) => {
    const request = http.request(
      { host: '127.0.0.1', port, path: pathname, method: 'POST', headers },
      (response) => {
        const chunks = [];
        response.on('data', (chunk) => chunks.push(chunk));
        response.on('end', () => resolve({
          status: response.statusCode,
          body: Buffer.concat(chunks).toString('utf8'),
        }));
        response.on('error', reject);
      },
    );
    request.setTimeout(3000, () => request.destroy(new Error('HTTP request timed out')));
    request.on('error', reject);
    request.write(chunks[0]);
    setTimeout(() => {
      for (const chunk of chunks.slice(1)) request.write(chunk);
      request.end();
    }, 20);
  });
}

test('body reconstruction waits for the incoming stream to end', () => {
  const proxyRequest = fakeProxyRequest('application/json');
  fixRequestBody(proxyRequest, { readableEnded: false, readableLength: 0, body: { value: 'partial' } });
  assert.deepEqual(proxyRequest.writes, []);
  assert.equal(proxyRequest.headers['Content-Length'], undefined);
});

test('parsed JSON and form bodies are reconstructed with the correct byte length', () => {
  for (const [type, body, expected] of [
    ['application/json', { value: 'café' }, '{"value":"café"}'],
    ['application/x-www-form-urlencoded', { value: 'a b' }, 'value=a%20b'],
  ]) {
    const proxyRequest = fakeProxyRequest(type);
    fixRequestBody(proxyRequest, { readableEnded: true, body });
    assert.deepEqual(proxyRequest.writes, [expected]);
    assert.equal(proxyRequest.headers['Content-Length'], Buffer.byteLength(expected));
  }
});

test('chunked and parsed requests reach a local upstream intact', { timeout: 10000 }, async (t) => {
  const upstream = http.createServer((request, response) => {
    const chunks = [];
    request.on('data', (chunk) => chunks.push(chunk));
    request.on('end', () => response.end(Buffer.concat(chunks)));
  });
  const targetPort = await listen(upstream);
  t.after(() => close(upstream));

  const app = express();
  app.use('/parsed', express.json());
  app.use(createProxyMiddleware('/parsed', {
    target: `http://127.0.0.1:${targetPort}`,
    onProxyReq: fixRequestBody,
    logLevel: 'silent',
  }));
  app.use(createProxyMiddleware('/stream', {
    target: `http://127.0.0.1:${targetPort}`,
    logLevel: 'silent',
  }));
  const proxyServer = http.createServer(app);
  const proxyPort = await listen(proxyServer);
  t.after(() => close(proxyServer));

  const streamed = await post(proxyPort, '/stream', ['first-', 'second-', 'third']);
  assert.equal(streamed.status, 200);
  assert.equal(streamed.body, 'first-second-third');

  const parsed = await post(proxyPort, '/parsed', ['{"value":', '"hello"}'], {
    'content-type': 'application/json',
  });
  assert.equal(parsed.status, 200);
  assert.deepEqual(JSON.parse(parsed.body), { value: 'hello' });
});

function echoMessage(url, value) {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(url);
    const timer = setTimeout(() => {
      socket.terminate();
      reject(new Error('WebSocket echo timed out'));
    }, 3000);
    socket.once('open', () => socket.send(value));
    socket.once('message', (message) => {
      clearTimeout(timer);
      socket.close();
      resolve(message.toString());
    });
    socket.once('error', (error) => {
      clearTimeout(timer);
      reject(error);
    });
  });
}

test('matched and unmatched WebSocket upgrades remain available to their handlers', { timeout: 10000 }, async (t) => {
  const upstream = http.createServer();
  const upstreamWs = new WebSocket.Server({ noServer: true });
  upstreamWs.on('connection', (socket) => socket.on('message', (message) => socket.send(message)));
  upstream.on('upgrade', (request, socket, head) => {
    upstreamWs.handleUpgrade(request, socket, head, (client) => upstreamWs.emit('connection', client, request));
  });
  const targetPort = await listen(upstream);
  t.after(async () => {
    for (const client of upstreamWs.clients) client.terminate();
    await close(upstream);
    upstreamWs.close();
  });

  const otherWs = new WebSocket.Server({ noServer: true });
  otherWs.on('connection', (socket) => socket.on('message', (message) => socket.send(message)));
  const proxy = createProxyMiddleware('/socket', {
    target: `http://127.0.0.1:${targetPort}`,
    ws: true,
    logLevel: 'silent',
  });
  const server = http.createServer((_request, response) => response.writeHead(404).end());
  server.on('upgrade', (request, socket, head) => {
    proxy.upgrade(request, socket, head);
    if (request.url === '/other') {
      otherWs.handleUpgrade(request, socket, head, (client) => otherWs.emit('connection', client, request));
    }
  });
  const port = await listen(server);
  t.after(async () => {
    for (const client of otherWs.clients) client.terminate();
    await close(server);
    otherWs.close();
  });

  assert.equal(await echoMessage(`ws://127.0.0.1:${port}/socket`, 'proxied'), 'proxied');
  assert.equal(await echoMessage(`ws://127.0.0.1:${port}/other`, 'other-handler'), 'other-handler');
});

test('upgrade sockets are protected from early errors during routing and when unmatched', { timeout: 5000 }, async () => {
  const proxy = createProxyMiddleware('/socket', {
    target: 'http://127.0.0.1:1',
    ws: true,
    logLevel: 'silent',
    router: () => new Promise(() => {}),
  });
  for (const pathname of ['/socket', '/other']) {
    const socket = new Socket();
    const request = { url: pathname, method: 'GET', headers: { upgrade: 'websocket' } };
    proxy.upgrade(request, socket, Buffer.alloc(0));
    await Promise.resolve();
    assert.ok(socket.listenerCount('error') > 0, `Missing socket guard for ${pathname}`);
    assert.doesNotThrow(() => socket.emit('error', new Error('test early socket error')));
    const closed = once(socket, 'close');
    socket.destroy();
    await closed;
    assert.equal(socket.listenerCount('error'), 0, `Socket guard leaked for ${pathname}`);
  }
});

test('a failed asynchronous WebSocket router closes the matched upgrade', { timeout: 10000 }, async (t) => {
  const proxy = createProxyMiddleware('/socket', {
    target: 'http://127.0.0.1:1',
    ws: true,
    logLevel: 'silent',
    router: async () => { throw new Error('test router failure'); },
    onError: () => {},
  });
  const server = http.createServer((_request, response) => response.writeHead(404).end());
  server.on('upgrade', proxy.upgrade);
  const port = await listen(server);
  t.after(() => close(server));

  const socket = new WebSocket(`ws://127.0.0.1:${port}/socket`);
  const error = once(socket, 'error');
  const [failure] = await error;
  assert.ok(failure instanceof Error);
  if (socket.readyState !== WebSocket.CLOSED) await once(socket, 'close');
});
