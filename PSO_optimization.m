function W_best = PSO_optimization(iter_nr, alpha, V_pattern, W0, PM, PdM, varargin)

if nargin > 6
    n_particles = varargin{1};
else
    n_particles = 40;
end

if nargin > 7
    w_max = varargin{2};
    w_min = varargin{3};
else
    w_max = 0.9;
    w_min = 0.4;
end

if nargin > 9
    c1 = varargin{4};
    c2 = varargin{5};
else
    c1 = 2.0;
    c2 = 2.0;
end

M = size(V_pattern, 1);
V = V_pattern(:, alpha);
dim = 2 * M;

particles = zeros(dim, n_particles);
for i = 1:n_particles
    noise_scale = 0.5 * (1 + 0.5*randn(1));
    noise = noise_scale * (randn(M, 1) + 1i*randn(M, 1)) / sqrt(M);
    W_init = W0 + noise;
    particles(:, i) = [real(W_init); imag(W_init)];
end

velocities = 0.1 * randn(dim, n_particles);
pbest_positions = particles;
pbest_fitness = zeros(1, n_particles);

for i = 1:n_particles
    pbest_fitness(i) = calculate_fitness(particles(:, i), V, PdM, alpha);
end

[gbest_fitness, gbest_idx] = min(pbest_fitness);
gbest_position = particles(:, gbest_idx);
fitness_history = zeros(1, iter_nr);

fprintf('PSO Optimization Started\n');
fprintf('Initial Best Fitness: %.6f\n', gbest_fitness);

for iter = 1:iter_nr
    w = w_max - (w_max - w_min) * iter / iter_nr;
    
    for i = 1:n_particles
        r1 = rand(dim, 1);
        r2 = rand(dim, 1);
        
        velocities(:, i) = w * velocities(:, i) + ...
                          c1 * r1 .* (pbest_positions(:, i) - particles(:, i)) + ...
                          c2 * r2 .* (gbest_position - particles(:, i));
        
        particles(:, i) = particles(:, i) + velocities(:, i);
        fitness = calculate_fitness(particles(:, i), V, PdM, alpha);
        
        if fitness < pbest_fitness(i)
            pbest_fitness(i) = fitness;
            pbest_positions(:, i) = particles(:, i);
            
            if fitness < gbest_fitness
                gbest_fitness = fitness;
                gbest_position = particles(:, i);
            end
        end
    end
    
    fitness_history(iter) = gbest_fitness;
    
    if mod(iter, 10) == 0 || iter == 1
        fprintf('Iteration %d/%d, Best Fitness: %.6f\n', ...
                iter, iter_nr, gbest_fitness);
    end
    
    if iter > 10 && abs(fitness_history(iter) - fitness_history(iter-5)) < 1e-6
        fprintf('Converged at iteration %d\n', iter);
        break;
    end
end

W_best = gbest_position(1:M) + 1i * gbest_position(M+1:end);

fprintf('PSO Optimization Completed\n');
fprintf('Final Best Fitness: %.6f\n', gbest_fitness);

end

function fitness = calculate_fitness(particle, V, PdM, alpha)
    M = length(particle) / 2;
    W = particle(1:M) + 1i * particle(M+1:end);
    PM_calc = abs(W' * V);
    fitness = sum(abs(PM_calc - PdM(alpha)).^2);
    fitness = fitness + 0.001 * norm(W)^2;
end
