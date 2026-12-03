**Cornea_correction:**

On some images, especially those whose names end with **Ly**, the vessel marking the limit of the cornea can be missing. To define the limit of the cornea, you can use the difference in texture. For example, in the images whose names end with **Ly**, the objects/sparkles outside the cornea are bigger and lighter than those inside.

On the image **E13-suture-BV-LV__T13**, a huge area was missed by the annotation. It seems that the model was perturbed by the illumination and the higher density of vessels/elements. To help the model detect the border of the cornea, note that most of the time the part outside the cornea has a fairly homogeneous width.

**Vessel_correction:**  
  
The vessels are inside the cornea. Vessels with lower or higher illumination are not really well detected. When you change the brightness of the images, vessels with a lower intensity are more visible.

Vessels on a background with a higher intensity can be missing.

Another important point is vessel connectivity: vessels start to grow from the border of the cornea, so a vessel alone in the middle of the cornea is impossible. It needs to be connected. When a connection is missing, it can be because of noise or because the gray level of the vessel is lower.