# Lab 2 (grade 3) lighting combined with Lab 3 (grade 3) texturing

This project keeps the previous Vulkan / GLFW / ImGui camera, spheres, trajectory animation, and single albedo texture.

## What's new

- `source/application.cpp`: one directional light (direction, color, intensity), configurable ambient light (color, intensity), specular color and shininess per sphere, camera `Target` editing, camera world position, scene-light parameters in the existing dynamic uniform buffer, accessible in vertex and fragment stages. ImGui window title changed to `Scene controls` and the redundant line describing the shared texture was removed.
- `shaders/sphere.vert`: forwards world-space position and normal to the fragment shader.
- `shaders/sphere.frag`: uses the Blinn–Phong lighting model (ambient + diffuse + specular), a single directional light, and the `earth.png` albedo texture.

## Run (from the repository root)

```bash
sudo apt install -y libstb-dev build-essential cmake ninja-build glslc libvulkan-dev
cmake --preset debug
cmake --build build-debug --parallel
./build-debug/vulkan-starter-app
```

If CMake has already configured the project, the build command recompiles the changed C++ code and GLSL shaders.

## UI

- Camera: projection type, FOV/orthographic height, near/far, yaw, pitch, distance, target position.
- Directional light: direction **toward the light**, color, intensity.
- Ambient light: color, intensity.
- Sphere: position, rotation, scale, albedo tint, specular color, shininess, trajectory animation.

The shader and C++ use the same `std140` uniform-block field layout. Only one dynamic UBO and one combined image sampler remain bound in the single descriptor set; no push constants or extra textures are used.

**Note:** Vulkan runtime validation was not available in the artifact-building environment; compile and test on your Ubuntu/WSL machine.
