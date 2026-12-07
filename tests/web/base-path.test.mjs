import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { normalizeBasePath, rewriteAssetUrls, withBase } from '../../src/base-path.mjs';
import { siteOrigin, skillUrl } from '../../src/observer-skill.mjs';
import { createApp } from '../../server/app.mjs';
import { loadConfig } from '../../server/config.mjs';
import { QuestionBank } from '../../server/bank.mjs';
import { MatchService } from '../../server/matches.mjs';

test('normalizeBasePath, withBase and rewriteAssetUrls handle root and subpath deployments', () => {
  assert.equal(normalizeBasePath(''), '/');
  assert.equal(normalizeBasePath('/'), '/');
  assert.equal(normalizeBasePath('lizhi'), '/lizhi/');
  assert.equal(normalizeBasePath('/lizhi'), '/lizhi/');
  assert.equal(normalizeBasePath('/lizhi/'), '/lizhi/');

  assert.equal(withBase('/api/login', '/'), '/api/login');
  assert.equal(withBase('/api/login', '/lizhi/'), '/lizhi/api/login');
  assert.equal(withBase('assets/images/a.png', '/lizhi/'), '/lizhi/assets/images/a.png');
  assert.equal(withBase('https://yunyancuo.com/x', '/lizhi/'), 'https://yunyancuo.com/x');
  assert.equal(withBase('data:image/png;base64,abc', '/lizhi/'), 'data:image/png;base64,abc');

  const sample = '<p><img src="/assets/images/demo.png" /> vs <img src=\'https://cdn.example.com/a.png\' /></p>';
  assert.equal(rewriteAssetUrls(sample, '/'), sample);
  assert.equal(
    rewriteAssetUrls(sample, '/lizhi/'),
    '<p><img src="/lizhi/assets/images/demo.png" /> vs <img src=\'https://cdn.example.com/a.png\' /></p>',
  );
});

test('siteOrigin and skillUrl preserve subpath mount prefix', () => {
  assert.equal(siteOrigin('https://yunyancuo.com/'), 'https://yunyancuo.com');
  assert.equal(siteOrigin('https://yunyancuo.com/lizhi/'), 'https://yunyancuo.com/lizhi');
  assert.equal(
    skillUrl('https://yunyancuo.com/lizhi/'),
    'https://yunyancuo.com/lizhi/skills/lizhi-study-observer/SKILL.md',
  );
});

test('server strips configured basePath prefix while keeping root health checks working', async t => {
  const bank = new QuestionBank(null, []);
  const config = loadConfig({
    storageDriver: 'files',
    resourceDriver: 'files',
    basePath: '/lizhi/',
    serveFrontend: false,
    jwtSecret: 'test-secret-that-is-long-enough-1234',
    sitePassword: 'test-site-password',
  });
  const service = new MatchService(bank, config);
  const app = createApp(bank, service, config);
  const server = http.createServer(app);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));
  const { port } = server.address();

  const prefixed = await fetch(`http://127.0.0.1:${port}/lizhi/api/health/live`);
  assert.equal(prefixed.status, 200);
  assert.deepEqual(await prefixed.json(), { ok: true });

  const direct = await fetch(`http://127.0.0.1:${port}/api/health/live`);
  assert.equal(direct.status, 200);
  assert.deepEqual(await direct.json(), { ok: true });
});
