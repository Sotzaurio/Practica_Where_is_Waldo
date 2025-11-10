%% Where's Waldo - Examen (NCC enmascarada + multi-escala + top-K)
% Ejecuta este archivo desde la carpeta Examen
clc; clear; close all;

% ======= CONFIGURACIÓN =======
IMG_BUSQUEDA = 'WhereIsWaldo.jpg';   % imagen grande
CARPETA_TPL  = 'templates';           % carpeta de plantillas

% Ordena las plantillas de más parecida a menos parecida a la escena
TPLS = { ...
    'WaldoCutHead.png', ...
    'WaldoHead.png', ...
    'WaldoCut.png', ...
    'WaldoFull.jpg' ...
    % 'WaldoCutBoat.jpeg'  % Úsala solo si corresponde a esa escena
};

SCALES = [0.6 0.75 0.9 1.0 1.15 1.3 1.45];   % factores de escala
TOPK   = 5;          % revisa hasta K picos por plantilla/escala
UMBRAL = 0.62;       % rechaza coincidencias débiles
MOSTRAR_TODOS = false; % <- apaga rectángulos amarillos (candidatos)

% ======= CARGA IMAGEN =======
assert(isfile(IMG_BUSQUEDA), 'No se encontró %s', IMG_BUSQUEDA);
Irgb = imread(IMG_BUSQUEDA);
I    = toGrayDouble(Irgb);

detecciones = [];  % acumulador de detecciones

% ======= BÚSQUEDA NCC ENMASCARADA =======
for k = 1:numel(TPLS)
    tplPath = fullfile(CARPETA_TPL, TPLS{k});
    if ~isfile(tplPath), continue; end

    Traw = imread(tplPath);
    T    = toGrayDouble(Traw);

    % Máscara automática: ignora fondo claro/blanco del recorte
    M = autoMaskFromRGB(Traw);   % 1 = píxel útil del template

    for s = 1:numel(SCALES)
        sf = SCALES(s);
        Ts = imresize(T, sf, 'bilinear');
        Ms = imresize(M, sf, 'nearest');

        [th, tw] = size(Ts);
        if th < 16 || tw < 16, continue; end
        if th >= size(I,1) || tw >= size(I,2), continue; end

        % Correlación cruzada normalizada con máscara (tamaño: H-th+1 x W-tw+1)
        C = masked_ncc(I, Ts, Ms);

        % Top-K picos
        [pks, idx] = maxk(C(:), TOPK);
        [yy, xx]   = ind2sub(size(C), idx);

        for i = 1:numel(pks)
            if pks(i) < UMBRAL, continue; end
            bbox = [xx(i), yy(i), tw, th];   % [x y w h] en coords de imagen
            detecciones = [detecciones; struct( ...
                'bbox', bbox, ...
                'score', pks(i), ...
                'template', TPLS{k}, ...
                'scale', sf)]; %#ok<AGROW>
        end
    end
end

% ======= VISUALIZACIÓN =======
figure('Name','Where is Waldo - Resultado','Color','w'); imshow(Irgb); hold on;

if isempty(detecciones)
    title('No se encontraron coincidencias fuertes. Ajusta escalas/umbral.');
    return;
end

% Ordena por score desc
[~,ord] = sort([detecciones.score], 'descend');
detecciones = detecciones(ord);

% (Opcional) dibuja candidatos en gris tenue
if MOSTRAR_TODOS
    for i = 1:numel(detecciones)
        bb = detecciones(i).bbox;
        rectangle('Position', bb, 'EdgeColor', [0.6 0.6 0.6], 'LineWidth', 1);
    end
end

% --- Resalta SOLO la mejor detección en AZUL ---
best = detecciones(1);
bb   = best.bbox;
cx   = bb(1) + bb(3)/2;
cy   = bb(2) + bb(4)/2;

bestColor = [0 0.447 0.741];  % azul MATLAB (contrasta con el fondo amarillo)
rectangle('Position', bb, 'EdgeColor', bestColor, 'LineWidth', 4);
plot(cx, cy, 'p', 'MarkerSize', 18, 'LineWidth', 2, 'Color', bestColor);  % marcador

% Etiqueta
text(bb(1), max(bb(2)-12,10), sprintf('Waldo (%.3f)', best.score), ...
     'Color', bestColor, 'FontWeight', 'bold', ...
     'BackgroundColor', 'w', 'Margin', 3);

% Zoom automático alrededor de Waldo
m = 40;  % margen en píxeles
xlim([max(bb(1)-m,1), min(bb(1)+bb(3)+m, size(Irgb,2))]);
ylim([max(bb(2)-m,1), min(bb(2)+bb(4)+m, size(Irgb,1))]);

title(sprintf('Waldo encontrado | score=%.3f | %s (x%.2f)', ...
    best.score, best.template, best.scale), 'Interpreter','none');

% (Opcional) guardar recorte de Waldo detectado:
% waldoCrop = imcrop(Irgb, bb);
% imwrite(waldoCrop, 'waldo_found.png');

hold off;

% ======= FUNCIONES AUXILIARES =======
function Ig = toGrayDouble(I)
    if size(I,3) == 3, I = rgb2gray(I); end
    Ig = im2double(I);
end

function M = autoMaskFromRGB(Trgb)
    % Máscara 1=útil, 0=fondo claro/blanco (reduce falsos positivos por fondo)
    Trgb = im2double(Trgb);
    if size(Trgb,3) ~= 3
        M = true(size(Trgb));
        return;
    end
    HSV = rgb2hsv(Trgb);
    V = HSV(:,:,3); S = HSV(:,:,2);
    mask_bg = (V > 0.92 & S < 0.25);  % “casi blanco”
    mask_bg = imopen(mask_bg, strel('disk',2));
    mask_bg = imclose(mask_bg, strel('disk',2));
    M = ~mask_bg;
end

function C = masked_ncc(I, T, M)
    % NCC con máscara binaria M (1=píxel válido del template)
    T = T .* M;
    N = sum(M(:));

    sumT  = sum(T(:));
    sumT2 = sum(T(:).^2);

    K  = rot90(M,2);            % para conv2 'valid'
    KT = rot90(M.*T,2);

    sumI  = conv2(I, K,  'valid');
    sumI2 = conv2(I.^2, K, 'valid');
    sumIT = conv2(I, KT, 'valid');

    num = sumIT - (sumI .* sumT)/N;
    den = sqrt( max(sumI2 - (sumI.^2)/N, 0) .* max(sumT2 - (sumT^2)/N, 0) ) + eps;

    C = num ./ den;             % rango [-1,1], tamaño (H-th+1, W-tw+1)
end
