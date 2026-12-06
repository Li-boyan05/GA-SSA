function [best_fit, convergence_curve] = BA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%BA_ALGORITHM  Bat Algorithm (BA) baseline.
%   [best_fit, convergence_curve] = BA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Frequency-tuned velocity update with a linearly decreasing inertia
%   weight, loudness-based acceptance, and re-initialization of the worst
%   bat every 10 iterations.
%   See GA_SSA_Algorithm for the common input/output interface.

    % --- Parameters ---
    w_max = 0.9; w_min = 0.4;      % inertia weight range
    Q_min = 0;    Q_max = 2;       % frequency range
    A = 0.5 * ones(n, 1);          % loudness

    if isscalar(lb)
        lb = ones(1, dim) * lb;
        ub = ones(1, dim) * ub;
    end
    pop = init_pop;
    v = zeros(n, dim);
    fitness = zeros(n, 1);
    convergence_curve = zeros(1, iter);
    for i = 1:n
        fitness(i) = fobj(pop(i, :));
    end
    [best_fit, g_best_idx] = min(fitness);
    best_pos = pop(g_best_idx, :);
    convergence_curve(1) = best_fit;

    % --- Main loop ---
    for t = 2:iter
        w = w_max - (w_max - w_min) * (t / iter);
        for i = 1:n
            Q = Q_min + (Q_max - Q_min) * rand();
            v(i, :) = w * v(i, :) + (pop(i, :) - best_pos) * A(i) * Q;
            new_pos = pop(i, :) + v(i, :);
            new_pos = max(min(new_pos, ub), lb);

            % Local random walk
            if rand() > 0.7
                new_pos = new_pos + 0.01 * (ub - lb) .* randn(1, dim);
                new_pos = max(min(new_pos, ub), lb);
            end

            f_new = fobj(new_pos);
            if (f_new <= fitness(i)) && (rand < A(i))
                pop(i, :) = new_pos;
                fitness(i) = f_new;
                if f_new < best_fit
                    best_pos = new_pos;
                    best_fit = f_new;
                    A(i) = A(i) * 0.98;
                end
            end
        end
        % Re-initialize the worst bat every 10 iterations
        if mod(t, 10) == 0
            [~, worst_idx] = max(fitness);
            pop(worst_idx, :) = lb + (ub - lb) .* rand(1, dim);
            fitness(worst_idx) = fobj(pop(worst_idx, :));
        end
        convergence_curve(t) = best_fit;
    end
end
