//! The skin's frame around a visualizer. The player draws the window's
//! frame as a picture and says where in it the scene goes; the scene is
//! drawn into a picture of that size and both are put on the window.

use crate::renderer::Gpu;
use std::sync::Arc;

/// The window as the player drew it, in screen pixels, and the rectangle
/// the scene fills.
#[derive(Debug)]
pub struct Framed {
    size: (u32, u32),
    /// `0x00RRGGBB`, row by row.
    pixels: Vec<u32>,
    /// x, y, width, height, inside `size`; none while the window shows no
    /// scene (shaded).
    content: Option<(u32, u32, u32, u32)>,
}

impl Framed {
    /// A frame of `size` pixels with the scene at `content`, or with no
    /// scene. Refused when the pixels do not fill the size, or the scene
    /// would not be inside.
    pub fn new(size: (u32, u32), pixels: Vec<u32>, content: Option<(u32, u32, u32, u32)>) -> Result<Framed, String> {
        let (w, h) = size;
        if w == 0 || h == 0 || pixels.len() != w as usize * h as usize {
            return Err(format!("a frame of {w}x{h} has {} pixels", pixels.len()));
        }
        if let Some((x, y, cw, ch)) = content {
            if cw == 0 || ch == 0 || x.saturating_add(cw) > w || y.saturating_add(ch) > h {
                return Err(format!("the scene at {content:?} is outside the {w}x{h} frame"));
            }
        }
        Ok(Framed { size, pixels, content })
    }

    /// The scene's rectangle on a window `window` big: the frame's own when
    /// the sizes agree, else stretched with the frame until the player
    /// draws one for the new size.
    pub fn content_on(&self, window: (u32, u32)) -> Option<(u32, u32, u32, u32)> {
        let (x, y, w, h) = self.content?;
        let along = |n: u32, to: u32, from: u32| (u64::from(n) * u64::from(to) / u64::from(from)) as u32;
        let (x, w) = span(along(x, window.0, self.size.0), along(w, window.0, self.size.0), window.0);
        let (y, h) = span(along(y, window.1, self.size.1), along(h, window.1, self.size.1), window.1);
        Some((x, y, w, h))
    }
}

/// A start and a length kept inside `0..whole`, at least one pixel long.
fn span(start: u32, len: u32, whole: u32) -> (u32, u32) {
    let start = start.min(whole.saturating_sub(1));
    (start, len.min(whole - start).max(1))
}

const SHADER: &str = "
    @group(0) @binding(0) var picture: texture_2d<f32>;
    @group(0) @binding(1) var pick: sampler;
    struct Out { @builtin(position) at: vec4f, @location(0) uv: vec2f }
    @vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
        let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
        return Out(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
    }
    @fragment fn fs(v: Out) -> @location(0) vec4f {
        return vec4f(textureSample(picture, pick, v.uv).rgb, 1.0);
    }
";
const FRAME_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;

/// Puts the frame and the scene's picture on the window.
pub(crate) struct Compositor {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    output: wgpu::TextureFormat,
    /// The frame last uploaded, kept to upload a new one only when it changes.
    frame: Option<(Arc<Framed>, wgpu::BindGroup)>,
    scene: Option<Picture>,
}

/// The scene's picture, drawn by the renderer and read here.
struct Picture {
    size: (u32, u32),
    view: wgpu::TextureView,
    group: wgpu::BindGroup,
}

impl Compositor {
    pub(crate) fn new(gpu: &Gpu, output: wgpu::TextureFormat) -> Compositor {
        let d = &gpu.device;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let texture = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[entry(0, texture), entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering))],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: output, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        // Pixel for pixel while the sizes agree; a stretched frame stays sharp.
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor::default());
        Compositor { pipeline, layout, sampler, output, frame: None, scene: None }
    }

    /// The picture the scene is drawn into, `size` big.
    pub(crate) fn scene_view(&mut self, gpu: &Gpu, size: (u32, u32)) -> wgpu::TextureView {
        if self.scene.as_ref().is_none_or(|p| p.size != size) {
            let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
            let view = texture(gpu, size, self.output, usage).create_view(&Default::default());
            let group = self.group(gpu, &view);
            self.scene = Some(Picture { size, view, group });
        }
        self.scene.as_ref().expect("made above").view.clone()
    }

    /// Draws `framed` over the whole of `output`, `window` big, and the
    /// scene's picture in its content.
    pub(crate) fn draw(&mut self, gpu: &Gpu, output: &wgpu::TextureView, framed: &Arc<Framed>, window: (u32, u32)) {
        self.upload(gpu, framed);
        let Some((_, frame)) = &self.frame else { return };
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let attachment = wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            };
            let mut pass =
                encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[Some(attachment)], ..Default::default() });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, frame, &[]);
            pass.draw(0..3, 0..1);
            if let (Some((x, y, w, h)), Some(scene)) = (framed.content_on(window), &self.scene) {
                pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
                pass.set_scissor_rect(x, y, w, h);
                pass.set_bind_group(0, &scene.group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        gpu.queue.submit([encoder.finish()]);
    }

    fn upload(&mut self, gpu: &Gpu, framed: &Arc<Framed>) {
        if self.frame.as_ref().is_some_and(|(f, _)| Arc::ptr_eq(f, framed)) {
            return;
        }
        let (w, h) = framed.size;
        let picture = texture(gpu, (w, h), FRAME_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        // 0x00RRGGBB in little-endian bytes is blue, green, red: BGRA, alpha unused.
        let bytes: Vec<u8> = framed.pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
        gpu.queue.write_texture(
            picture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let group = self.group(gpu, &picture.create_view(&Default::default()));
        self.frame = Some((framed.clone(), group));
    }

    fn group(&self, gpu: &Gpu, view: &wgpu::TextureView) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }
}

fn texture(gpu: &Gpu, (width, height): (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    let most = gpu.device.limits().max_texture_dimension_2d;
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: width.clamp(1, most), height: height.clamp(1, most), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_must_be_filled_and_hold_its_scene() {
        assert!(Framed::new((4, 4), vec![0; 15], Some((0, 0, 1, 1))).unwrap_err().contains("15 pixels"));
        assert!(Framed::new((4, 4), vec![0; 16], Some((2, 2, 3, 1))).unwrap_err().contains("outside"));
        assert!(Framed::new((4, 4), vec![0; 16], Some((0, 0, 0, 1))).is_err());
        assert!(Framed::new((4, 4), vec![0; 16], Some((2, 2, 2, 2))).is_ok());
        assert!(Framed::new((4, 4), vec![0; 16], None).is_ok(), "a shaded window shows no scene");
    }

    #[test]
    fn the_scene_stretches_with_a_frame_of_another_size() {
        let f = Framed::new((10, 10), vec![0; 100], Some((2, 3, 6, 5))).unwrap();
        assert_eq!(f.content_on((10, 10)), Some((2, 3, 6, 5)));
        assert_eq!(f.content_on((20, 30)), Some((4, 9, 12, 15)));
        assert_eq!(f.content_on((1, 1)), Some((0, 0, 1, 1)));
    }

    #[test]
    fn the_frame_surrounds_the_scene_on_the_window() {
        let Some(gpu) = crate::renderer::tests::gpu() else { return };
        const RED: u32 = 0x00ff_0000;
        let framed = Arc::new(Framed::new((4, 4), vec![RED; 16], Some((2, 2, 2, 2))).unwrap());
        let format = crate::renderer::tests::FORMAT;
        let mut c = Compositor::new(&gpu, format);
        let scene = c.scene_view(&gpu, (2, 2));
        clear(&gpu, &scene, wgpu::Color::GREEN);
        let window = crate::renderer::tests::output(&gpu);
        c.draw(&gpu, &window.create_view(&Default::default()), &framed, (4, 4));
        let pixels = crate::renderer::tests::pixels(&gpu, &window);
        assert_eq!(pixels[0], [255, 0, 0, 255], "the frame's corner");
        assert_eq!(pixels[5], [255, 0, 0, 255], "the frame inside its corner");
        assert_eq!(pixels[4 * 2 + 2], [0, 255, 0, 255], "the scene's corner");
        assert_eq!(pixels[4 * 3 + 3], [0, 255, 0, 255], "the scene");
    }

    fn clear(gpu: &Gpu, view: &wgpu::TextureView, color: wgpu::Color) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let attachment = wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(color), store: wgpu::StoreOp::Store },
        };
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[Some(attachment)], ..Default::default() }));
        gpu.queue.submit([encoder.finish()]);
    }
}
