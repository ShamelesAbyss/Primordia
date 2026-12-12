// The optical layer only: it cannot write into the field.
struct View {
    center: vec2f,
    coverage: vec2f,
    texel: vec2f,
    interpolate: u32,
    pad: u32,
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
    let color = s.rgb * (1.05 + 0.75 * edge) + gloss * vec3f(0.10, 0.30, 0.38);
    return vec4f(color + veil, 1.0);
}
