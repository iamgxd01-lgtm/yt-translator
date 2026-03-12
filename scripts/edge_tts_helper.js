#!/usr/bin/env node
/**
 * Edge TTS helper — calls Microsoft Edge TTS via WebSocket with DRM headers.
 * Usage: node edge_tts_helper.js <voice> <output_path> <text>
 *
 * Works through HTTP proxy (reads http_proxy/https_proxy env vars).
 * Outputs 24kHz MP3 audio.
 */

const WebSocket = require('ws');
const fs = require('fs');
const crypto = require('crypto');
const { HttpsProxyAgent } = require('https-proxy-agent');

const WSS_URL = "wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1";
const TOKEN = "6A5AA1D4EAFF4E9FB37E23D68491D6F4";
const SEC_MS_GEC_VERSION = "1-143.0.3650.75";

// Generate DRM Sec-MS-GEC token (same algorithm as edge-tts Python)
function generateSecMsGec() {
  const ticks = BigInt(Date.now()) * 10000n + 621355968000000000n;
  const roundedTicks = ticks - (ticks % 3000000000n);
  const strToHash = `${roundedTicks}${TOKEN}`;
  return crypto.createHash('sha256').update(strToHash, 'utf8').digest('hex').toUpperCase();
}

function connectId() {
  return crypto.randomBytes(16).toString('hex');
}

function ssml(voice, text) {
  return `<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='zh-CN'>` +
    `<voice name='${voice}'>` +
    `<prosody pitch='+0Hz' rate='+0%' volume='+0%'>` +
    `${text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}` +
    `</prosody></voice></speak>`;
}

async function synthesize(voice, text, outputPath) {
  const connId = connectId();
  const secMsGec = generateSecMsGec();
  const url = `${WSS_URL}?TrustedClientToken=${TOKEN}&ConnectionId=${connId}` +
    `&Sec-MS-GEC=${secMsGec}&Sec-MS-GEC-Version=${SEC_MS_GEC_VERSION}`;

  // Use proxy if available
  const proxy = process.env.https_proxy || process.env.HTTPS_PROXY ||
                process.env.http_proxy || process.env.HTTP_PROXY;

  const wsOpts = {
    headers: {
      'Pragma': 'no-cache',
      'Cache-Control': 'no-cache',
      'Origin': 'chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold',
      'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0',
      'Accept-Encoding': 'gzip, deflate, br, zstd',
      'Accept-Language': 'en-US,en;q=0.9',
    }
  };
  if (proxy) {
    wsOpts.agent = new HttpsProxyAgent(proxy);
  }

  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url, wsOpts);
    const audioChunks = [];
    let resolved = false;

    ws.on('open', () => {
      // Send config
      ws.send(
        `Content-Type:application/json; charset=utf-8\r\n` +
        `Path:speech.config\r\n\r\n` +
        `{"context":{"synthesis":{"audio":{"metadataoptions":{"sentenceBoundaryEnabled":"false","wordBoundaryEnabled":"false"},"outputFormat":"audio-24khz-96kbitrate-mono-mp3"}}}}`
      );

      // Send SSML
      const requestId = connectId();
      ws.send(
        `X-RequestId:${requestId}\r\n` +
        `Content-Type:application/ssml+xml\r\n` +
        `X-Timestamp:${new Date().toISOString()}\r\n` +
        `Path:ssml\r\n\r\n` +
        ssml(voice, text)
      );
    });

    ws.on('message', (data) => {
      if (data instanceof Buffer) {
        const headerEnd = data.indexOf(Buffer.from('\r\n\r\n'));
        if (headerEnd !== -1) {
          audioChunks.push(data.slice(headerEnd + 4));
        }
      } else {
        const msg = data.toString();
        if (msg.includes('Path:turn.end')) {
          const audio = Buffer.concat(audioChunks);
          fs.writeFileSync(outputPath, audio);
          resolved = true;
          ws.close();
          resolve(audio.length);
        }
      }
    });

    ws.on('error', (err) => {
      if (!resolved) reject(err);
    });

    ws.on('close', () => {
      if (!resolved) {
        if (audioChunks.length > 0) {
          const audio = Buffer.concat(audioChunks);
          fs.writeFileSync(outputPath, audio);
          resolve(audio.length);
        } else {
          reject(new Error('WebSocket closed without audio data'));
        }
      }
    });

    setTimeout(() => {
      if (!resolved) {
        ws.close();
        reject(new Error('Timeout'));
      }
    }, 30000);
  });
}

// CLI
const [,, voice, outputPath, ...textParts] = process.argv;
const text = textParts.join(' ');

if (!voice || !outputPath || !text) {
  console.error('Usage: node edge_tts_helper.js <voice> <output_path> <text>');
  process.exit(1);
}

synthesize(voice, text, outputPath)
  .then(bytes => console.log(`OK ${bytes}`))
  .catch(err => {
    console.error(`ERROR ${err.message}`);
    process.exit(1);
  });
