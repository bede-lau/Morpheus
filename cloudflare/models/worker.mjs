// The bucket stays private. Only content-addressed, public GLBs can be read.
export default {
  async fetch(request, {MODELS}) {
    const url = new URL(request.url);
    const headers = new Headers({
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Expose-Headers': 'Content-Range, Accept-Ranges, ETag, Content-Disposition',
      'X-Content-Type-Options': 'nosniff',
    });
    const empty = status => new Response(null, {status, headers});
    if (!/^\/v1\/[a-f0-9]{64}\.glb$/.test(url.pathname)) return empty(404);
    if (request.method === 'OPTIONS') {
      headers.set('Access-Control-Allow-Methods', 'GET, HEAD, OPTIONS');
      headers.set('Access-Control-Allow-Headers', 'Range, If-None-Match');
      return empty(204);
    }
    if (!['HEAD', 'GET'].includes(request.method)) return empty(405);
    const key = url.pathname.slice(1);
    const head = request.method === 'HEAD';
    const range = !head && request.headers.get('range');
    let options = {};
    if (range) {
      const info = await MODELS.head(key);
      if (!info) return empty(404);
      const match = /^bytes=(\d*)-(\d*)$/.exec(range);
      const start = match?.[1] ? Number(match[1]) : Math.max(0, info.size - Number(match?.[2]));
      const end = match?.[1] && match[2] ? Math.min(Number(match[2]), info.size - 1) : info.size - 1;
      if (!match || start > end) {
        headers.set('Content-Range', 'bytes */' + info.size);
        return empty(416);
      }
      options = {range: {offset: start, length: end - start + 1}};
      headers.set('Content-Range', 'bytes ' + start + '-' + end + '/' + info.size);
    }
    const file = head ? await MODELS.head(key) : await MODELS.get(key, options);
    if (!file) return empty(404);
    headers.set('ETag', file.httpEtag);
    headers.set('Cache-Control', 'public, max-age=31536000, immutable');
    headers.set('Accept-Ranges', 'bytes');
    headers.set('Content-Type', 'model/gltf-binary');
    const name = url.searchParams.get('download');
    if (name && /^[a-zA-Z0-9_-]{1,100}\.glb$/.test(name)) {
      headers.set('Content-Disposition', 'attachment; filename="' + name + '"');
    }
    if (request.headers.get('if-none-match') === file.httpEtag) return empty(304);
    headers.set('Content-Length', String(options.range?.length ?? file.size));
    return new Response(head ? null : file.body, {status: range ? 206 : 200, headers});
  },
};
