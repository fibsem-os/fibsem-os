"""The Demo simulator's sample: one synthetic cryo-grid both beams and the FM image.

- ``scene``: the sample (`SampleScene`), what is on it, and what milling and imaging
  do to it
- ``solid``: the 3D renderer for the SEM and FIB views
- ``view``: a view's frame and layout, and what finishes an image (noise, charging)
- ``optics``: how the beam's settings show in an image
- ``layout``: placing round things apart on a grid
- ``shading``: how cells look in a configured simulator, as on real grids
- ``faults``: what goes wrong, and when
- ``labels``: the class of every pixel of an image, and a dataset writer
"""
