// Source of three.js in this folder: only the parts of three 0.188.0 that app.js uses.
// Rebuild after changing the list:
//   npm install three@0.188.0 esbuild
//   npx esbuild docs/vendor/three.entry.js --bundle --minify --format=esm --outfile=docs/vendor/three.js
export {
  BoxGeometry,
  BufferGeometry,
  DirectionalLight,
  EdgesGeometry,
  Group,
  HemisphereLight,
  Line,
  LineBasicMaterial,
  LineDashedMaterial,
  LineSegments,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  Plane,
  Raycaster,
  Scene,
  SphereGeometry,
  TOUCH,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";
export { OrbitControls } from "three/addons/controls/OrbitControls.js";
export { STLLoader } from "three/addons/loaders/STLLoader.js";
export { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";
