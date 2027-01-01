# Mask edge experiments in ImageMasking: what was tried, what it showed, what is left

Written 2026-12-31. Covers the work of 2026-12-30 and 2026-12-31 on making the SAM 2 mask outlines better.
Nothing from these experiments is in the module, except one change from the first one (see 1).

## The short version

- SAM 2 draws the outline 1 to 4 pixels inside the real edge of the bone, on every session measured.
- Four ways of improving the outline were tried. Three changed the outline by a pixel or two; one (BiRefNet_HR)
  gave visibly better edges but does not know what the specimen is.
- Three reconstruction comparisons (TRIAL3 skull, primate skull twice) found no change in the model that is larger
  than what two runs on identical masks differ by. Murat's reading of the last one: "the tiniest improvement on the
  cusps, but nothing worth the effort".
- So the accuracy of the mask outline, at the level of a few pixels, is not what limits the model. Work on masks
  is worth more where it changes which parts are in the mask, or the texture, than where it moves the outline.

## How the current masking works (the starting point)

SAM 2.1 (large) sees each whole photo squeezed to 1024 x 1024 and answers with a mask of 256 x 256 cells, which is
enlarged to the photo's size. For a 6000 x 4000 photo one cell is about 23 x 16 pixels; the enlarged outline is
smooth, not stepped. The steps seen on screen in the module are believed to come from its 2048-pixel preview
image (not confirmed).

## 1. Fine-edge pass: a second SAM 2 pass in tiles along the outline (2026-12-30, removed)

- What: after the normal masks, 1536-pixel tiles along the outline were run through SAM 2 again, prompted with
  the first mask.
- Test: TRIAL3 skull, 480 photos, three reconstructions (normal masks twice, fine-edge masks once).
- Masks: 0.5-0.7% of the mask's pixels changed, mostly added.
- Model: fine-edge against normal differed by a median 0.007-0.012 mm; the two normal runs differed from each
  other by 0.012 mm. Teeth, zygomatic arch and thin walls looked the same.
- Cost: masking 2.9 -> 7.4 minutes for 480 photos.
- Verdict (Murat): minor gains in the texture, not worth the time. Removed.
- Kept from that work: seed clicks are fed to SAM 2 one after another (commit a84e34f); this fixed gaps that
  could not be filled with more clicks.
- Also rejected then: colour-driven edge snapping (guided filter, GrabCut). It fails on dark bone against a dark
  background.
- Full report and pictures: /home/maga/speed_tests/edge_masks/REPORT.md

## 2. "Improved masking": SAM 2 sees a box around the specimen (2026-12-30/31, discarded)

- What: instead of the whole photo, SAM 2 got the box around the seed masks plus 10% of its longer side, one box
  per set. On the mountain beaver the box was 1984 x 1024 of 4608 x 3456 pixels, so SAM 2 worked at 2.3 times
  the resolution across and 3.4 times down.
- Test: mountain beaver UWBM_82409, 320 photos of 16 MP, specimen 5% of the frame. Masks only, no reconstruction.
- Result: the outline moved less than 1 pixel for half of its length and less than 3 pixels for 95%. Openings
  and gaps between bones came out cleaner. Whole-part decisions flipped on some photos (putty support, an
  incisor), in both directions: 19 of 320 photos changed by more than 2% (the same method twice: 0.6% at most).
- Cost: 94 s against 88 s.
- Verdict (Murat): "we are talking about possibly about one pixel of gain". Branch deleted.
- Also built and discarded with it: an overlay of the previous run's outline and a "differs from the earlier run"
  flag, for comparing a re-run with the masks it replaced.

## 3. Two pretrained networks on the same beaver session (2026-12-31, masks only)

HQ-SAM 2 (SysCV/sam-hq, Apache 2.0):
- Its high-quality head fails with point prompts: seed masks came out partial or empty.
- Started from the standard seeds, its propagation differs from today's masks by about 1% (IoU 0.991).
- Adds nothing over the box.

BiRefNet_HR (ZhengPeng7; code and weights MIT; trained at 2048 x 2048 on DIS-TR, the terms of that dataset were
not checked):
- Run on the specimen's box. Best edges and teeth of everything tried.
- It is not told what the specimen is, so it takes the putty and the stand as part of it.
- Limited to a 24-pixel band around today's outline, it still adds putty where skull meets putty, and cannot open
  a gap deeper than the band.
- Its outline lies a median 1.5 pixels outside SAM 2's along 65% of the outline.
- Cost: 0.67 s per photo for the network, 1.1 s for the whole step, about 11 GB on the GPU; about 7.5 minutes
  for 320 photos against 1.5.
- No reconstruction was run from these masks (they do not come from ImageMasking).

The comparison pictures were in /home/maga/speed_tests/boxmask, deleted on 2026-12-31.

## 4. Where the outline sits relative to the bone edge (2026-12-31, measurement)

For 36 photos per session, the brightness of the original photo was taken in rings one pixel wide inside and
outside the mask's outline. The edge is taken as the place where brightness is halfway between the background
(20-60 px outside) and the bone just inside (6-12 px inside).

| Session | Photo size | Edge lies outside the mask by | Middle half of the photos |
|---|---|---|---|
| Mountain beaver | 4608 x 3456 | 0.8 px | 0.7-1.4 px |
| Primate skull (TRIAL1) | 6000 x 4000 | 2.0 px | 1.5-2.3 px |
| Tibia (TRIAL7) | 6000 x 4000 | 3.8 px | 3.1-5.1 px |

The masks are tight in all three, by an amount that differs between sessions. The halfway point is a proxy: blur
and overexposure widen the edge, so these figures are uncertain by about a pixel. The method needs brightness
contrast between specimen and background.

## 5. Growing each set's masks to the measured edge (2026-12-31, discarded)

- What: after a set is masked, the offset of 4. is measured in 24 of its photos, and every mask of the set is
  grown by the median, rounded, 5 pixels at most. Built as an off-by-default checkbox in ImageMasking on a
  throwaway branch, run through the module from the saved seeds.
- Test: primate skull, 4 sets of 180 photos masked, 240 photos reconstructed from each version (no markers).
- Masks: edge measured at 1.4, 2.0, 1.7 and 2.1 px; grown by 1, 2, 2 and 2 px; 0.25-0.58% more mask area. The
  grown masks are exactly the normal masks plus the growth. On sharp edges the grown cut-out picks up a thin
  dark rim of background; on blurred edges it takes in the soft transition; narrow openings in the mask shrink.
- Models: 5,544,185 against 5,507,404 faces; 95% of each surface within 0.9 mesh cells of the other; 0.40% and
  0.37% of the surface more than 3 cells from the other model, scattered through the nasal cavity, orbits and
  palate, not along the tooth row or the arches. Loose pieces held 11,361 against 4,579 faces.
- Not done: the same input twice (so no figure for chance in this test), and no comparison of the textures.
- Cost: about 15-20 s more masking per set of 180 photos.
- Verdict (Murat, after looking at the edge views and models): the tiniest improvement on the cusps, nothing
  worth the effort. Branch deleted.
- Pictures: in this folder, shown below (edges/, model_difference.png).
- Other files, on the workstation only, kept until Murat removes them: /home/maga/speed_tests/maskgrow
  (plain/model, grown/model_aligned, trial1_grown); normal masks in /home/maga/speed_tests/memfit/trial1_masked.

### Pictures of the mask-growing test

Where the two models differ by more than 3 mesh cells:

![Where the two primate models differ](model_difference.png)

Edge views: 24 windows from 12 photos of sets 1 and 2, at full photo resolution, enlarged. Each picture shows,
left to right: the photo; the outlines (cyan: normal mask, yellow: grown mask); the cut-out from the normal mask;
the cut-out from the grown mask. The photo's name and the window's position are printed in the picture. Windows
were chosen where the outline is sharp and has contrast, so they are not a random sample.

![Edge view, set 1, photo T7_080, window 1](edges/TRIAL1_s1_T7_080_1.png)

All 24: [s1_T6_020_1](edges/TRIAL1_s1_T6_020_1.png), [s1_T6_020_2](edges/TRIAL1_s1_T6_020_2.png), [s1_T6_080_1](edges/TRIAL1_s1_T6_080_1.png), [s1_T6_080_2](edges/TRIAL1_s1_T6_080_2.png), [s1_T6_140_1](edges/TRIAL1_s1_T6_140_1.png), [s1_T6_140_2](edges/TRIAL1_s1_T6_140_2.png), [s1_T7_020_1](edges/TRIAL1_s1_T7_020_1.png), [s1_T7_020_2](edges/TRIAL1_s1_T7_020_2.png), [s1_T7_080_1](edges/TRIAL1_s1_T7_080_1.png), [s1_T7_080_2](edges/TRIAL1_s1_T7_080_2.png), [s1_T7_140_1](edges/TRIAL1_s1_T7_140_1.png), [s1_T7_140_2](edges/TRIAL1_s1_T7_140_2.png), [s2_T6_020_1](edges/TRIAL1_s2_T6_020_1.png), [s2_T6_020_2](edges/TRIAL1_s2_T6_020_2.png), [s2_T6_080_1](edges/TRIAL1_s2_T6_080_1.png), [s2_T6_080_2](edges/TRIAL1_s2_T6_080_2.png), [s2_T6_140_1](edges/TRIAL1_s2_T6_140_1.png), [s2_T6_140_2](edges/TRIAL1_s2_T6_140_2.png), [s2_T7_020_1](edges/TRIAL1_s2_T7_020_1.png), [s2_T7_020_2](edges/TRIAL1_s2_T7_020_2.png), [s2_T7_080_1](edges/TRIAL1_s2_T7_080_1.png), [s2_T7_080_2](edges/TRIAL1_s2_T7_080_2.png), [s2_T7_140_1](edges/TRIAL1_s2_T7_140_1.png), [s2_T7_140_2](edges/TRIAL1_s2_T7_140_2.png)

## What the five results say together

1. The outline can be moved by 1-4 pixels in several ways, and none of them changes the model measurably. Any
   point of the surface is on the silhouette in a few photos only and is seen face-on in many others.
2. Feeding SAM 2 more resolution (tiles, box) does not move the outline much. The inset is not a resolution limit.
3. The visible differences between methods are decisions, not edges: putty, supports, whether an opening is open.
4. The only method with clearly better edges (BiRefNet_HR) has the opposite weakness: it cannot be told what
   the specimen is.

## Not yet tried: possible next steps

Ordered by what I would do first. Items 1 and 2 cost little and decide whether the rest is worth doing.

1. **A chance baseline on the primate.** Run the 240-photo primate twice from identical masks. Without it, "the
   tiniest improvement on the cusps" cannot be told from two runs differing. About 35 minutes.
2. **A small set of hand-corrected masks.** About 40 photos over four specimens, outline corrected by hand at
   full resolution (teeth, arches, bone against putty). Any model can then be scored on its edges in minutes,
   without a reconstruction, and the 1-4 px inset gets a direct check.
3. **The close-up teeth session.** Cusp detail is more likely limited by how many pixels a tooth gets than by the
   mask. Already planned: occlusal close-ups of the primate, merged with the whole-skull photos.
4. **The case with the largest inset.** Growth was only tested where the inset is 1-2 px. The tibia has 3.8 px
   and thin bone in silhouette on both sides; if mask growth matters anywhere, it is there.
5. **SAM 2 decides, a second network draws the edge.** Fine-tune BiRefNet_HR (or another network of its kind)
   on our photos, with the SAM 2 mask given as an extra input so it knows what the specimen is. Labels exist for
   thousands of photos (TRIAL1-7, the 15 mountain beaver sessions), but they carry the inward offset of 4., so
   they need correcting first (grown by the measured offset, or by hand for a subset). This is the "train at
   higher resolution" option.
6. **Other pretrained models, masks only, on the set of 2.** For each: licence and current state to be checked
   before any use.
   - SAM 3 (Meta): successor to SAM 2 with prompts by concept; check whether its outline has the same inset.
   - Matting networks given the SAM 2 mask as a rough guide (ViTMatte; MatAnyone for sequences): they return how
     much of each edge pixel is specimen, which places the edge directly and handles the blurred transition.
   - Other networks of BiRefNet's kind (MVANet, InSPyReNet, BEN2), in case one separates bone from putty better.
   - Mask refiners that take a mask and the photo (CascadePSP, SegRefiner).
7. **Texture instead of geometry.** The fine-edge test saw small gains in the texture, and grown masks add a dark
   rim to the photos. Neither was measured. A texture measure along silhouette-facing surfaces would show
   whether tighter or looser masks are better for what is seen on the model.
8. **Change the photos instead of the masks.** A backdrop with more contrast to bone, or a second exposure with
   the specimen backlit, gives the silhouette directly. This belongs to the acquisition work.
9. **Speckles and fuzz downstream.** If loose pieces around cusps remain the complaint, depth-map filtering and
   meshing are the places to look; the mask experiments did not change them in a consistent direction.

## Do not repeat without new evidence

- Tiles or any zoom for SAM 2 (1, 2).
- HQ-SAM 2 with point prompts (3).
- A fixed dilation in pixels: the inset differs by session (4).
- Colour-driven snapping (guided filter, GrabCut) on dark bone against a dark background (1).
