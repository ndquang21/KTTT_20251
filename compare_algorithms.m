close all;
clear;
clc;

theta = (-90:0.1:90-0.1)*pi/180;
lambda = 1;
M = 12;

A = generateSteeringVector(theta, M, lambda);
desDirs_c = 0.0;

Q = 160;
phi = 1;
eqDir = -1:phi/Q:1-phi/Q;
Aq = generateQuantizedArrResponse(M, eqDir);

[PdM, P_refGen, W0] = generateDesPattern(eqDir, sin(desDirs_c), Aq);
P_init = ones(size(eqDir));
PM = P_init;
alpha = sort([find(ismember(eqDir, eqDir(1:4:end))), find(PdM)]);

W_ILS = zeros(M, 1);
W_PSO = zeros(M, 1);
W_PSO_const = zeros(M, 1);
W_PSO_adapt = zeros(M, 1);

time_ILS = 0;
time_PSO = 0;
time_PSO_const = 0;
time_PSO_adapt = 0;

error_ILS = 0;
error_PSO = 0;
error_PSO_const = 0;
error_PSO_adapt = 0;

fprintf('========================================\n');
fprintf('1. Running Two-Step ILS (Original)\n');
fprintf('========================================\n');
tic;
W_ILS = twoStepILS(50, alpha, Aq, W0, PM, PdM);
time_ILS = toc;

PM_ILS = abs(W_ILS' * Aq);
error_ILS = sum(abs(PM_ILS(:, alpha) - PdM(:, alpha)).^2);

fprintf('ILS Time: %.4f seconds\n', time_ILS);
fprintf('ILS Error (MSE): %.6f\n\n', error_ILS);

fprintf('========================================\n');
fprintf('2. Running PSO Basic\n');
fprintf('========================================\n');
tic;
W_PSO = PSO_optimization(50, alpha, Aq, W0, PM, PdM, 40, 0.9, 0.4, 2.0, 2.0);
time_PSO = toc;

PM_PSO = abs(W_PSO' * Aq);
error_PSO = sum(abs(PM_PSO(:, alpha) - PdM(:, alpha)).^2);

fprintf('PSO Time: %.4f seconds\n', time_PSO);
fprintf('PSO Error (MSE): %.6f\n\n', error_PSO);

fprintf('========================================\n');
fprintf('3. Running PSO with Constriction Factor\n');
fprintf('========================================\n');
tic;
W_PSO_const = PSO_constriction(50, alpha, Aq, W0, PM, PdM, 40, 4.1);
time_PSO_const = toc;

PM_PSO_const = abs(W_PSO_const' * Aq);
error_PSO_const = sum(abs(PM_PSO_const(:, alpha) - PdM(:, alpha)).^2);

fprintf('PSO-Constriction Time: %.4f seconds\n', time_PSO_const);
fprintf('PSO-Constriction Error (MSE): %.6f\n\n', error_PSO_const);

fprintf('========================================\n');
fprintf('4. Running Adaptive PSO\n');
fprintf('========================================\n');
tic;
W_PSO_adapt = PSO_adaptive(50, alpha, Aq, W0, PM, PdM, 40);
time_PSO_adapt = toc;

PM_PSO_adapt = abs(W_PSO_adapt' * Aq);
error_PSO_adapt = sum(abs(PM_PSO_adapt(:, alpha) - PdM(:, alpha)).^2);

fprintf('APSO Time: %.4f seconds\n', time_PSO_adapt);
fprintf('APSO Error (MSE): %.6f\n\n', error_PSO_adapt);

fprintf('========================================\n');
fprintf('COMPARISON SUMMARY\n');
fprintf('========================================\n');
fprintf('%-20s | %12s | %12s\n', 'Algorithm', 'Time (s)', 'Error (MSE)');
fprintf('----------------------------------------------------\n');
fprintf('%-20s | %12.4f | %12.6f\n', 'ILS (Original)', time_ILS, error_ILS);
fprintf('%-20s | %12.4f | %12.6f\n', 'PSO Basic', time_PSO, error_PSO);
fprintf('%-20s | %12.4f | %12.6f\n', 'PSO-Constriction', time_PSO_const, error_PSO_const);
fprintf('%-20s | %12.4f | %12.6f\n', 'Adaptive PSO', time_PSO_adapt, error_PSO_adapt);
fprintf('========================================\n');

figure('Name', 'Algorithm Comparison - Beam Patterns', 'Position', [50, 50, 1000, 700]);

subplot(2,2,1);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 1.5);
hold on;
plot(eqDir, 10*log10(abs(W_ILS'*Aq)/max(abs(W_ILS'*Aq))), 'b', 'LineWidth', 2);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
title('ILS (Original)');
legend('Desired', 'ILS Result', 'Location', 'best');

subplot(2,2,2);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 1.5);
hold on;
plot(eqDir, 10*log10(abs(W_PSO'*Aq)/max(abs(W_PSO'*Aq))), 'r', 'LineWidth', 2);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
title('PSO Basic');
legend('Desired', 'PSO Result', 'Location', 'best');

subplot(2,2,3);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 1.5);
hold on;
plot(eqDir, 10*log10(abs(W_PSO_const'*Aq)/max(abs(W_PSO_const'*Aq))), 'g', 'LineWidth', 2);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
title('PSO with Constriction Factor');
legend('Desired', 'PSO-Const Result', 'Location', 'best');

subplot(2,2,4);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 1.5);
hold on;
plot(eqDir, 10*log10(abs(W_PSO_adapt'*Aq)/max(abs(W_PSO_adapt'*Aq))), 'c', 'LineWidth', 2);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
title('Adaptive PSO');
legend('Desired', 'APSO Result', 'Location', 'best');

sgtitle('Comparison of Optimization Algorithms', 'FontSize', 14, 'FontWeight', 'bold');

figure('Name', 'All Algorithms Overlay', 'Position', [100, 100, 1000, 600]);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 2);
hold on;
plot(eqDir, 10*log10(abs(W_ILS'*Aq)/max(abs(W_ILS'*Aq))), 'b', 'LineWidth', 1.5);
plot(eqDir, 10*log10(abs(W_PSO'*Aq)/max(abs(W_PSO'*Aq))), 'r', 'LineWidth', 1.5);
plot(eqDir, 10*log10(abs(W_PSO_const'*Aq)/max(abs(W_PSO_const'*Aq))), 'g', 'LineWidth', 1.5);
plot(eqDir, 10*log10(abs(W_PSO_adapt'*Aq)/max(abs(W_PSO_adapt'*Aq))), 'c', 'LineWidth', 1.5);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
legend('Desired', 'ILS', 'PSO Basic', 'PSO-Constriction', 'Adaptive PSO', ...
       'Location', 'northoutside', 'NumColumns', 3);
title('Comparison of All Optimization Algorithms');

figure('Name', 'Performance Metrics Comparison', 'Position', [150, 150, 1000, 500]);

subplot(1,2,1);
algorithms = {'ILS', 'PSO', 'PSO-C', 'APSO'};
times = [time_ILS, time_PSO, time_PSO_const, time_PSO_adapt];
bar(times);
set(gca, 'XTickLabel', algorithms);
ylabel('Time (seconds)');
title('Computation Time Comparison');
grid on;

subplot(1,2,2);
errors = [error_ILS, error_PSO, error_PSO_const, error_PSO_adapt];
bar(errors);
set(gca, 'XTickLabel', algorithms);
ylabel('Mean Squared Error');
title('Optimization Error Comparison');
grid on;

sgtitle('Performance Metrics', 'FontSize', 14, 'FontWeight', 'bold');

results_table = table(...
    {'ILS'; 'PSO Basic'; 'PSO-Constriction'; 'Adaptive PSO'}, ...
    [time_ILS; time_PSO; time_PSO_const; time_PSO_adapt], ...
    [error_ILS; error_PSO; error_PSO_const; error_PSO_adapt], ...
    'VariableNames', {'Algorithm', 'Time_sec', 'Error_MSE'});

fprintf('\nResults saved in workspace as "results_table"\n');
disp(results_table);

fprintf('\n========================================\n');
fprintf('Comparison Completed Successfully\n');
fprintf('========================================\n');

%% Variable initialization
theta = (-90:0.1:90-0.1)*pi/180;
lambda = 1;
M = 12;

A = generateSteeringVector(theta, M, lambda);
desDirs_c = 0.0;

%% Array response for the equivalent directions
Q = 160;
phi = 1;
eqDir = -1:phi/Q:1-phi/Q;
Aq = generateQuantizedArrResponse(M, eqDir);

%% Reference beam
[PdM, P_refGen, W0] = generateDesPattern(eqDir, sin(desDirs_c), Aq);
P_init = ones(size(eqDir));
PM = P_init;
alpha = sort([find(ismember(eqDir, eqDir(1:4:end))), find(PdM)]);

%% Preallocate result storage
W_ILS = zeros(M, 1);
W_PSO = zeros(M, 1);
W_PSO_const = zeros(M, 1);
W_PSO_adapt = zeros(M, 1);

time_ILS = 0;
time_PSO = 0;
time_PSO_const = 0;
time_PSO_adapt = 0;

error_ILS = 0;
error_PSO = 0;
error_PSO_const = 0;
error_PSO_adapt = 0;

%% 1. Run Original ILS
fprintf('========================================\n');
fprintf('1. Running Two-Step ILS (Original)\n');
fprintf('========================================\n');
tic;
W_ILS = twoStepILS(50, alpha, Aq, W0, PM, PdM);
time_ILS = toc;

PM_ILS = abs(W_ILS' * Aq);
error_ILS = sum(abs(PM_ILS(:, alpha) - PdM(:, alpha)).^2);

fprintf('ILS Time: %.4f seconds\n', time_ILS);
fprintf('ILS Error (MSE): %.6f\n\n', error_ILS);

%% 2. Run PSO Basic
fprintf('========================================\n');
fprintf('2. Running PSO Basic\n');
fprintf('========================================\n');
tic;
W_PSO = PSO_optimization(50, alpha, Aq, W0, PM, PdM, 40, 0.9, 0.4, 2.0, 2.0);
time_PSO = toc;

PM_PSO = abs(W_PSO' * Aq);
error_PSO = sum(abs(PM_PSO(:, alpha) - PdM(:, alpha)).^2);

fprintf('PSO Time: %.4f seconds\n', time_PSO);
fprintf('PSO Error (MSE): %.6f\n\n', error_PSO);

%% 3. Run PSO with Constriction Factor
fprintf('========================================\n');
fprintf('3. Running PSO with Constriction Factor\n');
fprintf('========================================\n');
tic;
W_PSO_const = PSO_constriction(50, alpha, Aq, W0, PM, PdM, 40, 4.1);
time_PSO_const = toc;

PM_PSO_const = abs(W_PSO_const' * Aq);
error_PSO_const = sum(abs(PM_PSO_const(:, alpha) - PdM(:, alpha)).^2);

fprintf('PSO-Constriction Time: %.4f seconds\n', time_PSO_const);
fprintf('PSO-Constriction Error (MSE): %.6f\n\n', error_PSO_const);

%% 4. Run Adaptive PSO
fprintf('========================================\n');
fprintf('4. Running Adaptive PSO\n');
fprintf('========================================\n');
tic;
W_PSO_adapt = PSO_adaptive(50, alpha, Aq, W0, PM, PdM, 40);
time_PSO_adapt = toc;

PM_PSO_adapt = abs(W_PSO_adapt' * Aq);
error_PSO_adapt = sum(abs(PM_PSO_adapt(:, alpha) - PdM(:, alpha)).^2);

fprintf('APSO Time: %.4f seconds\n', time_PSO_adapt);
fprintf('APSO Error (MSE): %.6f\n\n', error_PSO_adapt);

%% Summary Table
fprintf('========================================\n');
fprintf('COMPARISON SUMMARY\n');
fprintf('========================================\n');
fprintf('%-20s | %12s | %12s\n', 'Algorithm', 'Time (s)', 'Error (MSE)');
fprintf('----------------------------------------------------\n');
fprintf('%-20s | %12.4f | %12.6f\n', 'ILS (Original)', time_ILS, error_ILS);
fprintf('%-20s | %12.4f | %12.6f\n', 'PSO Basic', time_PSO, error_PSO);
fprintf('%-20s | %12.4f | %12.6f\n', 'PSO-Constriction', time_PSO_const, error_PSO_const);
fprintf('%-20s | %12.4f | %12.6f\n', 'Adaptive PSO', time_PSO_adapt, error_PSO_adapt);
fprintf('========================================\n');

%% Plot Comparison - Beam Patterns
figure('Name', 'Algorithm Comparison - Beam Patterns', 'Position', [50, 50, 1000, 700]);

subplot(2,2,1);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 1.5);
hold on;
plot(eqDir, 10*log10(abs(W_ILS'*Aq)/max(abs(W_ILS'*Aq))), 'b', 'LineWidth', 2);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
title('ILS (Original)');
legend('Desired', 'ILS Result', 'Location', 'best');

subplot(2,2,2);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 1.5);
hold on;
plot(eqDir, 10*log10(abs(W_PSO'*Aq)/max(abs(W_PSO'*Aq))), 'r', 'LineWidth', 2);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
title('PSO Basic');
legend('Desired', 'PSO Result', 'Location', 'best');

subplot(2,2,3);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 1.5);
hold on;
plot(eqDir, 10*log10(abs(W_PSO_const'*Aq)/max(abs(W_PSO_const'*Aq))), 'g', 'LineWidth', 2);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
title('PSO with Constriction Factor');
legend('Desired', 'PSO-Const Result', 'Location', 'best');

subplot(2,2,4);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 1.5);
hold on;
plot(eqDir, 10*log10(abs(W_PSO_adapt'*Aq)/max(abs(W_PSO_adapt'*Aq))), 'c', 'LineWidth', 2);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
title('Adaptive PSO');
legend('Desired', 'APSO Result', 'Location', 'best');

sgtitle('Comparison of Optimization Algorithms', 'FontSize', 14, 'FontWeight', 'bold');

%% Plot Comparison - All in One
figure('Name', 'All Algorithms Overlay', 'Position', [100, 100, 1000, 600]);
plot(eqDir, 10*log10(PdM/max(PdM)), 'm--', 'LineWidth', 2);
hold on;
plot(eqDir, 10*log10(abs(W_ILS'*Aq)/max(abs(W_ILS'*Aq))), 'b', 'LineWidth', 1.5);
plot(eqDir, 10*log10(abs(W_PSO'*Aq)/max(abs(W_PSO'*Aq))), 'r', 'LineWidth', 1.5);
plot(eqDir, 10*log10(abs(W_PSO_const'*Aq)/max(abs(W_PSO_const'*Aq))), 'g', 'LineWidth', 1.5);
plot(eqDir, 10*log10(abs(W_PSO_adapt'*Aq)/max(abs(W_PSO_adapt'*Aq))), 'c', 'LineWidth', 1.5);
xlabel('Equivalent directions');
ylabel('|A|, dB');
xlim([-1 1]);
ylim([-35, 1]);
grid on;
legend('Desired', 'ILS', 'PSO Basic', 'PSO-Constriction', 'Adaptive PSO', ...
       'Location', 'northoutside', 'NumColumns', 3);
title('Comparison of All Optimization Algorithms');

%% Bar Chart - Performance Metrics
figure('Name', 'Performance Metrics Comparison', 'Position', [150, 150, 1000, 500]);

subplot(1,2,1);
algorithms = {'ILS', 'PSO', 'PSO-C', 'APSO'};
times = [time_ILS, time_PSO, time_PSO_const, time_PSO_adapt];
bar(times);
set(gca, 'XTickLabel', algorithms);
ylabel('Time (seconds)');
title('Computation Time Comparison');
grid on;

subplot(1,2,2);
errors = [error_ILS, error_PSO, error_PSO_const, error_PSO_adapt];
bar(errors);
set(gca, 'XTickLabel', algorithms);
ylabel('Mean Squared Error');
title('Optimization Error Comparison');
grid on;

sgtitle('Performance Metrics', 'FontSize', 14, 'FontWeight', 'bold');

%% Save Results to File
results_table = table(...
    {'ILS'; 'PSO Basic'; 'PSO-Constriction'; 'Adaptive PSO'}, ...
    [time_ILS; time_PSO; time_PSO_const; time_PSO_adapt], ...
    [error_ILS; error_PSO; error_PSO_const; error_PSO_adapt], ...
    'VariableNames', {'Algorithm', 'Time_sec', 'Error_MSE'});

fprintf('\nResults saved in workspace as "results_table"\n');
disp(results_table);

fprintf('\n========================================\n');
fprintf('Comparison Completed Successfully\n');
fprintf('========================================\n');
