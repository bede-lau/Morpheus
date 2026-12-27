import {test} from 'node:test';
import assert from 'node:assert/strict';
import worker from '../cloudflare/models/worker.mjs';

const path = '/v1/' + 'a'.repeat(64) + '.glb';
const metadata = {size: 6, httpEtag: '"v1"'};
const env = {MODELS:{
  async head(key){return key === path.slice(1) ? metadata : null},
  async get(key,{range}){
    if(!await this.head(key))return null;
    return {...metadata, body:range?'abcdef'.slice(range.offset,range.offset+range.length):'abcdef'};
  },
}};
function get(url=path, method='GET', headers={}){
  return worker.fetch(new Request('https://example.org'+url,{method,headers}),env);
}
test('read-only public GLBs with immutable CORS and validated downloads',async()=>{
  for(const url of ['/','/private','/v1/foo.glb',path+'.txt',path.replace('a','b')])assert.equal((await get(url)).status,404);
  for(const verb of ['POST','DELETE','PUT'])assert.equal((await get(path,verb)).status,405);
  assert.equal((await get(path,'OPTIONS')).status,204);
  const head=await get(path,'HEAD');
  assert.equal(head.headers.get('Content-Length'),'6');
  assert.equal(await head.text(),'');
  const file=await get(path+'?download=so101.glb');
  assert.equal(file.headers.get('Access-Control-Allow-Origin'),'*');
  assert.match(file.headers.get('Content-Disposition'),/attachment.*so101.glb/);
  assert.match(file.headers.get('Cache-Control'),/immutable/);
  assert.equal(await file.text(),'abcdef');
  assert.equal((await get(path+'?download=x%0A.glb')).headers.get('Content-Disposition'),null);
  assert.equal((await get(path,'GET',{'if-none-match':'"v1"'})).status,304);
});
test('single byte ranges, open ends and suffixes',async()=>{
  for(const [range,text] of [['0-2','abc'],['4-','ef'],['-2','ef'],['2-10','cdef']]){
    const file=await get(path,'GET',{range:'bytes='+range});
    assert.equal(file.status,206);
    assert.equal(file.headers.get('Content-Length'),String(text.length));
    assert.equal(await file.text(),text);
  }
  for(const range of ['-','-0','2-1','0-1,3-4','7-'])assert.equal((await get(path,'GET',{range:'bytes='+range})).status,416);
});
