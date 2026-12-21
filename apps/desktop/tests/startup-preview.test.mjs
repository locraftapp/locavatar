import assert from 'node:assert/strict';
import test from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

test('loading desktop renders two local posters, not the not-yet-created API image', async () => {
  const vite = await createServer({ server: { middlewareMode: true, ws: false } });
  try {
    const { LiveWorkspace } = await vite.ssrLoadModule('/src/views/LiveWorkspace.tsx');
    const status = {
      phase: 'loading', error: null, languages: ['zh', 'en'], busy: false,
      configured_dialogue: false, sizes: ['288'], size: '288', fit: 'pad',
      avatar_width: 288, avatar_height: 512,
      output_width: 288, output_height: 512, voices: [], voice: '', server_clock_ms: 0,
    };
    const noop = () => {};
    const html = renderToStaticMarkup(React.createElement(LiveWorkspace, {
      endpoint: 'http://127.0.0.1:18894',
      modelRoot: 'test', workDir: 'test', defaultImagePath: '',
      locale: 'en', status, online: true, voices: [], activeVoice: '',
      mossReady: false, llmModels: [], selectedLlmId: '',
      onSelectLlmId: noop, onSelectVoice: noop, onRefreshVoices: noop, onRefreshStatus: noop,
    }));
    assert.match(html, /alt="Portrait"/);
    assert.match(html, /alt="Avatar"/);
    assert.doesNotMatch(html, /\/api\/avatar-live\/poster/);
  } finally {
    await vite.close();
  }
});
