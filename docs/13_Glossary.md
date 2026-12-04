# 13. Glossary

Plain definitions of every term the documents rely on.

| Term | Meaning |
|---|---|
| **Alpha** | Transparency of each pixel, from 0 (fully transparent) to 1 (fully opaque). A matte is an alpha image |
| **Atomic write** | Writing a file so it appears complete or not at all: write to `<name>.partial`, then rename |
| **Baseline (test)** | A stored, accepted result (for example 3 expected mattes per clip) that later runs are compared with |
| **CFR / VFR** | Constant / variable frame rate. In VFR files frames are not evenly spaced in time |
| **Chunk** | A group of frames processed or stored together: mask storage uses 16 to 32 frames, matting uses a planned span of frames |
| **Composite** | Combining a foreground with a background using a matte |
| **Crop budget** | Maximum number of pixels (in megapixels, MP) given to the matting model for one frame. Default 0.42 MP |
| **Crop waste** | Area of the crop used for a whole chunk divided by the average per-frame crop area; high values mean the subject moves a lot |
| **CUDA / cuDNN** | Nvidia's GPU computing platform and its neural-network library. PyTorch needs both |
| **Draft / Final** | Draft: tracker mask only (fast). Final: tracker plus matting (slow, soft edges) |
| **EdgeTAM** | A small, fast video object tracker derived from SAM 2. Apache-2.0 |
| **Edge filter (guided filter)** | An image filter that makes a soft matte follow edges in the real frame. Optional here |
| **FFmpeg / ffprobe** | Free command-line tools for reading, probing and writing video |
| **FFV1** | A lossless video codec, very small for flat images such as mattes |
| **FP32 / FP16** | 32-bit and 16-bit floating-point arithmetic. FP16 is faster only on GPUs designed for it; on the reference GPU it was slower |
| **Frame index** | A table of every frame in the video with its position, built when the file is opened |
| **Hydra** | A configuration library used by EdgeTAM and MatAnyone. A reason to keep the two in separate processes |
| **IoU** | Intersection over union: overlap of two masks, 1.0 = identical, 0 = no overlap |
| **Keys (AI / locked)** | A frame's mask is either produced by the tracker (AI key, may be overwritten) or edited by the user (locked key, never overwritten) |
| **Lock file** | A file a running session holds open exclusively, so another run can tell whether the session's owner is still alive |
| **Mask** | A black-and-white image saying which pixels belong to the subject |
| **MatAnyone 2** | A video matting model that produces soft alpha from a first-frame mask. Human-focused. Non-commercial licence |
| **Matte** | The soft-edged alpha image of the subject used in an editor to cut it out |
| **Matting** | Producing a soft, detailed alpha (hair, motion blur) rather than a hard mask |
| **MediaInfo** | A tool that lists a file's properties (codec, size, rate, colour). The owner wants exports to keep them |
| **MP** | Megapixel, one million pixels |
| **NVDEC / NVENC** | Nvidia hardware video decoder / encoder |
| **Orphan session** | A session folder left by a run that ended abnormally |
| **Partial file** | An export in progress named `<name>.partial`, never the final name |
| **Pending decision (P-nn)** | A decision deliberately postponed to a named test |
| **Pixel format** | How colour is stored per pixel (for example `yuv420p`, `gray`) |
| **Prompt** | What the user gives the tracker: point clicks, a box, or an existing mask |
| **Propagate** | Carry a mask from the prompted frame to following (or preceding) frames |
| **Proxy** | A smaller copy of the video (at most 720p) used for scrubbing and tracking |
| **ProRes** | Apple's editing codec. 422 HQ is 10-bit; 4444 can carry alpha. Resolve decodes it on Windows |
| **PyInstaller one-folder** | Packaging a Python app as a folder of files (not a self-extracting single file) |
| **Reference PC** | The one tested machine: i5-10300H, 16 GB RAM, GTX 1650 Ti 4 GB |
| **Re-seed** | Restart matting at a chunk's first frame using the tracker's mask |
| **Rotoscoping** | Cutting a subject out of video frame by frame |
| **Rotation tag** | Metadata telling players to turn the picture (phone clips); editors display the rotated picture |
| **Session** | One open video and its temporary working folder |
| **Shared memory** | Memory two processes can both read, used to pass frames without copying files |
| **Spike** | A short experiment script measuring one thing (`spikes/`) |
| **Supervisor** | The part of the UI process that starts, watches and stops worker processes |
| **Tracker** | The model that follows the subject from frame to frame |
| **VRAM** | Memory on the graphics card (4 GB on the reference PC) |
| **VRAM guard** | The rule set that keeps GPU memory under 3.2 GB and prevents silent spilling |
| **Warm session** | A model that stays loaded while the user works, so prompts answer instantly |
| **WDDM** | Windows' graphics memory manager. It silently moves GPU memory to system RAM when the GPU is full, which causes severe slowdowns |
| **Worker** | A separate process doing heavy work: media, tracker, matting or export |
