# Лабораторная №3 — текстурирование (базовое задание, оценка 3)

Проект **сделан поверх присланной первой лабораторной**. Сохранены: орбитальная камера (Yaw/Pitch/Distance), перспективная/ортографическая проекции, FOV/Near/Far, до 8 сфер, их Position/Rotation/Scale/Color, анимация Trajectory с Play/Pause/Restart/Speed/Radius/Height/Waves/Spin и окно ImGui.

### Новое в лабораторной №3
- Одна альбедо-текстура `textures/earth.png` для всех сфер; загрузка PNG из файловой системы через `stb_image.h`.
- Нормали и UV-координаты для сферы (`source/sphere.hpp`); визуализация текстуры через `texture()` во фрагментном шейдере.
- Создание `VkImage`, `VkImageView`, `VkSampler`, запись с использованием staging-буфера и смены image layouts (`source/texture.cpp`).
- Вершинный и индексный буферы размещаются в `DEVICE_LOCAL` памяти через staging и `vkCmdCopyBuffer` (`source/graphics.cpp`).
- Один `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC` с выровненными данными всех сфер и **один** descriptor set для UBO + image/sampler (`source/application.cpp`).
- Никаких push-констант, переключения материалов или сложного сэмплирования: только базовое задание.

### Ubuntu / WSL
```bash
sudo apt install -y build-essential cmake ninja-build git libvulkan-dev glslc libstb-dev
cd ~/cg-labs
cmake --preset debug
cmake --build build-debug --parallel
./build-debug/vulkan-starter-app
```

**Запускать из корня проекта** — текстура загружается по относительному пути `textures/earth.png`, шейдеры из `shaders/*.spv`.

### Что сохранено из предыдущей работы
Все настройки камеры, управления объектами и анимации; `Color` теперь умножает **цвет пикселей текстуры**, а не цвет вершины. В присланном архиве отдельной панели освещения и WASD-управления нет; соответственно, их не удаляли.

### Откуда текстура
`earth.png` — учебная эквиректангулярная карта материков по данным Natural Earth (public domain), сгенерированная для проекта. Заменять можно любым PNG с такой же развёрткой.
