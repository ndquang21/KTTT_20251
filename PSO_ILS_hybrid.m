function W_best = PSO_ILS_hybrid(iter_nr_PSO, iter_nr_ILS, alpha, V_pattern, W0, PM, PdM, varargin)

fprintf('========================================\n');
fprintf('Hybrid PSO-ILS Optimization\n');
fprintf('========================================\n');

fprintf('\n--- Phase 1: PSO Global Search ---\n');
tic;
if nargin > 7
    W_PSO = PSO_optimization(iter_nr_PSO, alpha, V_pattern, W0, PM, PdM, ...
                            varargin{1}, varargin{2}, varargin{3}, varargin{4}, varargin{5});
else
    W_PSO = PSO_optimization(iter_nr_PSO, alpha, V_pattern, W0, PM, PdM);
end
time_PSO = toc;

PM_PSO = abs(W_PSO' * V_pattern);
error_PSO = sum(abs(PM_PSO(:, alpha) - PdM(:, alpha)).^2);

fprintf('PSO Phase completed in %.4f seconds\n', time_PSO);
fprintf('PSO Error: %.6f\n', error_PSO);

fprintf('\n--- Phase 2: ILS Local Refinement ---\n');
tic;
W_best = twoStepILS(iter_nr_ILS, alpha, V_pattern, W_PSO, PM_PSO, PdM);
time_ILS = toc;

PM_final = abs(W_best' * V_pattern);
error_final = sum(abs(PM_final(:, alpha) - PdM(:, alpha)).^2);

fprintf('ILS Phase completed in %.4f seconds\n', time_ILS);
fprintf('Final Error: %.6f\n', error_final);

fprintf('\n--- Hybrid Algorithm Summary ---\n');
fprintf('Total Time: %.4f seconds\n', time_PSO + time_ILS);
fprintf('Initial Error (W0): %.6f\n', sum(abs(PM(:, alpha) - PdM(:, alpha)).^2));
fprintf('After PSO: %.6f (Improvement: %.2f%%)\n', error_PSO, ...
        (1 - error_PSO/sum(abs(PM(:, alpha) - PdM(:, alpha)).^2))*100);
fprintf('After ILS: %.6f (Improvement: %.2f%%)\n', error_final, ...
        (1 - error_final/error_PSO)*100);
fprintf('========================================\n');

end
