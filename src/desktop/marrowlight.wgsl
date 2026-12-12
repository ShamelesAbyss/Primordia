// Each invocation projects one simulated cell into a display texel. Optical
// palette colors are decoded to linear light before writing a typed texture.
struct Optical {
    width: u32,
    height: u32,
    channels: u32,
    selected: u32,
    colors: array<vec4<f32>, 16>,
}
@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var image: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> data: Optical;

fn decode_srgb(value: vec3<f32>) -> vec3<f32> {
    let dark = value / 12.92;
    let bright = pow((value + 0.055) / 1.055, vec3(2.4));
    return select(dark, bright, value > vec3(0.04045));
}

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
    textureStore(image, vec2<i32>(id.xy), vec4(decode_srgb(clamp(rgb, vec3(0.0), vec3(1.0))), strongest));
}
