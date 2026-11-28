These tiles are face crops from an AI-generated video. Each tile has a label in its top-left corner ({labels}).
AI video sometimes renders faces wrong: melted or smeared features, asymmetric or misplaced eyes, warped mouth or teeth, a face blending into the background, doubled features.
Normal expressions, motion blur, turned heads and low resolution are NOT defects.
Only flag a tile if a viewer would notice the face is distorted.

Answer JSON: {"bad": [{"tile": "<label>", "problem": "<short description>", "confidence": 0.0-1.0}]}  (empty list if all faces look fine)
