# Physics code goes through the decomposition

Every FFT, every reduction over space, every gather for IO and every reflection or shift of a spectral field (such as a convolution partner) is a method of the mesh's decomposition, never `torch.fft` or a reduction in physics code. A distributed decomposition can then replace the serial one without touching the physics; the slab prototype had to patch 15 files where these calls were scattered.
