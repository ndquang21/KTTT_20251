close all;
clear;
clc;

theta = (-90:0.1:90-0.1)*pi/180;
lambda = 1;
M = 12;

A = generateSteeringVector(theta, M, lambda);
desDirs_c = 0.0;
W_ref = zeros(M, size(desDirs_c, 2));

Q = 160;
phi = 1;
eqDir = -1:phi/Q:1-phi/Q;
Aq = generateQuantizedArrResponse(M, eqDir);

[PdM, P_refGen, W0] = generateDesPattern(eqDir, sin(desDirs_c), Aq);
P_init = ones(size(eqDir));
PM = P_init;
alpha = sort([find(ismember(eqDir, eqDir(1:4:end))), find(PdM)]);

fprintf('========================================\n');
fprintf('Starting PSO Optimization\n');
fprintf('========================================\n');

tic;
W_ref(:, 1) = PSO_optimization(50, alpha, Aq, W0, PM, PdM, 40, 0.9, 0.4, 2.0, 2.0);
time_PSO = toc;
fprintf('PSO Optimization Time: %.4f seconds\n', time_PSO);

PM_final = abs(W_ref'*Aq);
error_PSO = sum(abs(PM_final(:, alpha) - PdM(:, alpha)).^2);
fprintf('Final Error (MSE): %.6f\n', error_PSO);

figure('Name', 'PSO Optimization Result', 'Position', [100, 100, 800, 600]);
plot(eqDir, zeros(size(eqDir)), 'k-', 'LineWidth', 1);
hold on
plot(eqDir, 10*log10(PdM/max(PdM)), 'm-*', 'LineWidth', 1.5)
hold on
plot(eqDir, 10*log10(P_refGen/max(P_refGen)), '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.5)
hold on
plot(eqDir, 10*log10(abs(W_ref'*Aq)/max(abs(W_ref'*Aq))), 'r', 'LineWidth', 2)
legend('Zero Line', 'Desired', 'Conventional 12-element ULA', 'PSO Optimized', ...
    'Location', 'northoutside', 'NumColumns', 4)
xlabel('Equivalent directions')
ylabel('|A|, dB')
xlim([-1 1])
ylim([-35, 1])
grid on
title('PSO Beamforming Optimization for JCAS')

spacing = 0.2;
deltas = -0.8:spacing:0.8;
W_dd = zeros(M, size(deltas, 2));

for i=1:size(deltas, 2)
    W_dd(:, i) = displacePattern(W_ref, deltas(i), M);
end

figure('Name', 'PSO Multibeam Pattern', 'Position', [150, 150, 800, 600]);
hold on
for i = 1:size(deltas, 2)
    plot(eqDir, 10*log10(abs(W_dd(:, i)'*Aq)/max(abs(W_dd(:, i)'*Aq))))    
end
xlim([-1 1])
ylim([-35, 0])
xlabel('Equivalent directions')
ylabel('|A|, dB')
grid on
title('PSO Optimized Multibeam Scanning Pattern')

ro = 0.5;
W_dd = W_dd./vecnorm(W_dd, 2, 2);
W_t = zeros(M, size(deltas, 2)-1);

comBeamIdx = cast(size(deltas, 2)/2, 'uint32');
j=1;
for i = 1:size(W_dd, 2)
    if i~=comBeamIdx
        W_t(:, j) = sqrt(ro)*W_dd(:, comBeamIdx) + sqrt(1-ro)*W_dd(:, i);
        j = j + 1;
    end
end

figure('Name', 'PSO Combined Communication-Sensing Beams', 'Position', [200, 200, 800, 600]);
hold on;
for i = 1:size(W_t, 2)
    plot(theta, 10*log10(abs(W_t(:, i)'*A)/max(abs(W_t(:, i)'*A))));
end
xlabel('\theta, rad')
ylabel('|A(\theta)|, dB')
grid on
xlim([-pi/2, pi/2])
ylim([-15, 0])
title('PSO Combined Communication-Sensing Multibeam')

fprintf('========================================\n');
fprintf('PSO Optimization Completed Successfully\n');
fprintf('========================================\n');
