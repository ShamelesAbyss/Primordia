// Each invocation projects one simulated cell into a display texel. Optical
// colors are encoded sRGB bytes, viewed as sRGB by the presentation shader.
struct Optical {
    width: u32,
    height: u32,
    channels: u32,
    selected: u32,
    colors: array<vec4<f32>, 16>,
}
@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> data: Optical;

@compute @workgroup_size(8, 8)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= data.width || id.y >= data.height { return; }
    let site = id.y * data.width + id.x;
    var emission = vec3(0.0);
    var luminous = 0.0;
    var strongest = 0.0;
    var absorber = 0.0;
    for (var ch = 0u; ch < data.channels; ch++) {
        let density = clamp(state[site * data.channels + ch], 0.0, 1.0);
        let color = data.colors[ch];
        if color.a != 0.0 {
            let power = density * density;
            emission += power * color.rgb;
            luminous += power;
            strongest = max(strongest, density);
        } else {
            absorber = max(absorber, density);
        }
    }
    var rgb = emission * (sqrt(strongest) * (1.0 - 0.85 * absorber) / max(luminous, 0.000001));
    if site == data.selected {
        rgb = vec3(245.0, 220.0, 255.0) / 255.0;
    }
    textureStore(image, vec2<i32>(id.xy), vec4(rgb, strongest));
}
