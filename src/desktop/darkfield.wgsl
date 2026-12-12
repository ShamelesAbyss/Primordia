// The optical layer only: it cannot write into the field.
struct View {
    center: vec2f,
    coverage: vec2f,
    texel: vec2f,
    interpolate: u32,
    phase_optics: u32,
}

@group(0) @binding(0) var cells: texture_2d<f32>;
@group(0) @binding(1) var optical: sampler;
@group(0) @binding(2) var<uniform> view: View;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vertex_main(@builtin(vertex_index) n: u32) -> Vertex {
    let p = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0))[n];
    return Vertex(vec4f(p, 0.0, 1.0), p * vec2f(0.5, -0.5) + 0.5);
}

fn point_sample(uv: vec2f) -> vec4f {
    let dim = vec2i(textureDimensions(cells));
    let xy = clamp(vec2i(uv * vec2f(dim)), vec2i(0), dim - vec2i(1));
    return textureLoad(cells, xy, 0);
}

@fragment
fn fragment_main(input: Vertex) -> @location(0) vec4f {
    let uv = (input.uv - 0.5) / view.coverage + view.center;
    let margin = vec3f(0.006, 0.004, 0.015);
    if any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0)) {
        return vec4f(margin, 1.0);
    }
    if view.interpolate == 0u {
        return vec4f(point_sample(uv).rgb + margin, 1.0);
    }
    // Finite differences of the sampled presentation field, not a new
    // simulated membrane. Soft edges and illumination are visualization.
    let s = textureSampleLevel(cells, optical, uv, 0.0);
    let dx = textureSampleLevel(cells, optical, uv + vec2f(view.texel.x, 0.0), 0.0).a
           - textureSampleLevel(cells, optical, uv - vec2f(view.texel.x, 0.0), 0.0).a;
    let dy = textureSampleLevel(cells, optical, uv + vec2f(0.0, view.texel.y), 0.0).a
           - textureSampleLevel(cells, optical, uv - vec2f(0.0, view.texel.y), 0.0).a;
    let edge = min(0.7, length(vec2f(dx, dy)));
    let gloss = max(0.0, -0.6 * dx - 0.8 * dy);
    let veil = margin * (1.2 - 0.6 * length(uv - 0.5));
    if view.phase_optics != 0u {
        // Hue comes from the direction of the measured presentation
        // gradient, not from a species label. Far-field samples make the
        // directional optical halo wider without increasing the grid.
        let gradient = vec2f(dx, dy);
        let angle = atan2(dy, dx + 0.000001);
        let film = 0.52 + 0.48 * cos(vec3f(1.2, 3.0, 5.1) + angle + 7.0 * s.a);
        let d = 2.5 * view.texel;
        let a = textureSampleLevel(cells, optical, uv + d, 0.0).a;
        let b = textureSampleLevel(cells, optical, uv - d, 0.0).a;
        let c = textureSampleLevel(cells, optical, uv + vec2f(d.x, -d.y), 0.0).a;
        let e = textureSampleLevel(cells, optical, uv + vec2f(-d.x, d.y), 0.0).a;
        let surround = 0.25 * (a + b + c + e);
        let contrast = s.a - surround;
        let rim = smoothstep(0.018, 0.55, length(gradient));
        let halo = smoothstep(0.018, 0.34, max(0.0, -contrast));
        let body = s.rgb * (0.40 + 1.9 * max(0.0, contrast));
        let membrane = 0.46 * rim * film;
        let spill = 0.18 * halo * vec3f(0.52, 0.16, 1.0);
        let light = body + membrane + spill;
        let mapped = light / (1.0 + light);
        return vec4f(mapped + 0.42 * veil, 1.0);
    }
    let color = s.rgb * (1.05 + 0.75 * edge) + gloss * vec3f(0.10, 0.30, 0.38);
    return vec4f(color + veil, 1.0);
}
