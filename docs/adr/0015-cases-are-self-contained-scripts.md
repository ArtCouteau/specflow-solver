# Cases are self-contained Python scripts

A case is one script importing nothing but `specflow`, building every object with its dependencies explicitly and taking only the mesh size and the output directory; another configuration is a copy, and validation is a script that launches the cases and judges their files. Rejected: configuration files, which in every earlier generation ended up read deep in the numerics through a global context, and a shared `build()` for the tests, which kept the cases from being copied out.
