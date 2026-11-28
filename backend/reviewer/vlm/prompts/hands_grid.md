These tiles are close-up crops of hands from an AI-generated video. Each tile has a label in its top-left corner ({labels}).
AI video often renders hands wrong: extra or missing fingers, fused or melted fingers, impossible joints, a hand merging into an object or another hand, a malformed palm.
For each tile decide if the hand is clearly malformed. A hand that is blurry, partly hidden, cut off by the frame or holding something is NOT malformed by itself.
Only flag a tile if a viewer would notice something anatomically wrong.

Answer JSON: {"bad": [{"tile": "<label>", "problem": "<short description>", "confidence": 0.0-1.0}]}  (empty list if all hands look fine)
