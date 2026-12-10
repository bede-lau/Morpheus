"""Render each exported GLB to a small transparent thumbnail with Three.js."""
import base64
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
catalog = root / "src/catalog"
items = json.loads((catalog / "index.json").read_text())["models"]


def serve(route):
    path = route.request.url.removeprefix("http://catalog.local/")
    if not path:
        route.fulfill(content_type="text/html", body="""
        <script type="importmap">{"imports":{"three":"/build/three.module.js"}}</script>
        """)
    elif path.endswith(".js"):
        route.fulfill(path=root / "node_modules/three" / path, content_type="text/javascript")
    else:
        route.fulfill(path=catalog / path)


with sync_playwright() as pw:
    browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
    page = browser.new_page()
    page.route("**/*", serve)
    page.goto("http://catalog.local/")
    page.evaluate("""async () => {
      const T = await import('three');
      const {GLTFLoader} = await import('/examples/jsm/loaders/GLTFLoader.js');
      const renderer = new T.WebGLRenderer({alpha:true, antialias:true});
      renderer.setSize(160,160);
      const camera = new T.OrthographicCamera(-1,1,1,-1,.01,100);
      camera.up.set(0,0,1);
      camera.position.set(5,3,2.1);
      camera.lookAt(0,0,0);
      const scene = new T.Scene(), light = new T.DirectionalLight(0xffffff,2.2);
      light.position.set(4,1,6);
      scene.add(light,new T.HemisphereLight(0xffffff,0xdde3ef,1.8));
      window.renderModel = async id => {
        const {scene:robot} = await new GLTFLoader().loadAsync('/'+id+'.glb');
        scene.add(robot);
        const box = new T.Box3().setFromObject(robot,true);
        robot.position.sub(box.getCenter(new T.Vector3()));
        const size = box.getSize(new T.Vector3());
        camera.zoom = 1.65 / Math.max(size.x,size.y,size.z);
        camera.updateProjectionMatrix();
        renderer.render(scene,camera);
        const data = renderer.domElement.toDataURL('image/webp',.9);
        scene.remove(robot);
        robot.traverse(o => {if(o.isMesh){o.geometry.dispose();o.material.dispose()}});
        return data.split(',')[1];
      };
    }""")
    for item in items:
        data = page.evaluate("id => window.renderModel(id)", item["id"])
        (catalog / (item["id"] + ".webp")).write_bytes(base64.b64decode(data))
    browser.close()
    print(f"Rendered {len(items)} previews")
