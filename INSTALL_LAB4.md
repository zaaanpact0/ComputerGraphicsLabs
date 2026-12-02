# Лабораторная №4 — базовое задание (карта теней)

## Установка поверх текущей лабораторной №2+№3

Сначала сделайте резервную копию `cp -a ~/cg-labs ~/cg-labs-backup-before-lab4`.

Из `~/cg-labs` распакуйте архив изменений **с заменой**:

```bash
cd ~/cg-labs
unzip -o /mnt/c/Users/Leonid/Downloads/cg-labs-lab4-basic-changes.zip -d .
```

Архив не имеет вложенной папки `cg-labs`: изменённые файлы попадают в `source/` и `shaders/`.

## Сборка

```bash
sudo apt install -y build-essential cmake ninja-build libvulkan-dev glslc libstb-dev
cd ~/cg-labs
cmake --preset debug
cmake --build build-debug --parallel
./build-debug/vulkan-starter-app
```

Требуются Vulkan 1.3 и включённая поддержка `dynamicRendering` у видеодрайвера. Vulkan 1.3 требуется именно для нового depth-only прохода. Необязательная альбедо-текстура из текущей версии (`textures/earth.png`) должна оставаться на месте.

## Изменённые файлы

- `source/application.cpp`: пол, depth-only pipeline, depth image, comparison sampler, shadow map pass через `vkCmdBeginRendering`, основной проход, новые параметры ImGui, сохранено освещение Блинна–Фонга и анимация сфер.
- `source/graphics_internal.cpp`: запрос Vulkan 1.3 и `VkPhysicalDeviceVulkan13Features.dynamicRendering`.
- `shaders/shadow.vert`: **новый файл** — геометрия с точки зрения солнца.
- `shaders/sphere.vert`: добавление координат в мировом пространстве и матрицы света.
- `shaders/sphere.frag`: `sampler2DShadow` и проверка видимости.
- `CMakeLists.txt`: компиляция `shadow.vert`, обнаружение `stb_image.h`.

## Что должно быть видно

Сферу над серым полом. Под сферой — тень от направленного света. При изменении направления света тень меняет положение. Ползунки `Shadow area`, `Depth bias`, `Slope bias` меняют покрытие карты и смещение глубины. Существующие `Camera`, `Directional light`, `Ambient light`, `Objects` и `Trajectory` сохранены.

## Как объяснить на защите

Каждый кадр до основной отрисовки запускается depth-only проход через `vkCmdBeginRendering` и `vkCmdEndRendering`: сцена проецируется из точки зрения солнца, в `VkImage` записывается глубина. Основной шейдер переводит мировые координаты фрагмента в координаты света и через `sampler2DShadow` сравнивает глубины с помощью `VkSampler.compareEnable = VK_TRUE`, `compareOp = VK_COMPARE_OP_LESS`. Если фрагмент закрыт другой геометрией от солнца, прямое освещение Блинна–Фонга не учитывается, но остаётся ambient.

**Ограничение проверки**: в среде подготовки нет полного Vulkan SDK/зависимостей проекта, поэтому успешная компиляция и запуск здесь не подтверждены. Если компилятор выдаст ошибку, пришлите полный вывод сборки.
