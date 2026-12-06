function [best_fit, convergence_curve] = GOA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%GOA_ALGORITHM  Grasshopper Optimization Algorithm (GOA) baseline.
%   [best_fit, convergence_curve] = GOA_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Positions are driven by pairwise social forces s(r) = f*exp(-r/l) - exp(-r)
%   and the comfort-zone coefficient c, which decreases linearly over time.
%   See GA_SSA_Algorithm for the common input/output interface.

    % --- Parameters ---
    c_max = 1;
    c_min = 0.00004;

    if isscalar(lb)
        lb = ones(1, dim) * lb;
        ub = ones(1, dim) * ub;
    end

    pop = init_pop;
    fitness = zeros(n, 1);
    convergence_curve = zeros(1, iter);

    % Initial fitness
    for i = 1:n
        fitness(i) = fobj(pop(i, :));
    end

    % Initial best solution
    [best_fit, g_best_idx] = min(fitness);
    best_pos = pop(g_best_idx, :);

    convergence_curve(1) = best_fit;

    for t = 2:iter
        % Linearly decreasing coefficient c
        c = c_max - t * ((c_max - c_min) / iter);

        pop_temp = pop;
        for i = 1:n
            S_i_total = zeros(1, dim);
            % Total social interaction force on grasshopper i
            for j = 1:n
                if i ~= j
                    dist = norm(pop(j, :) - pop(i, :));
                    r_ij_vec = (pop(j, :) - pop(i, :)) / (dist + eps);
                    xj_xi = 2 + rem(dist, 2);
                    s_ij = (ub - lb) * (c / 2) * S_func(xj_xi) .* r_ij_vec;
                    S_i_total = S_i_total + s_ij;
                end
            end
            % Position update
            pop_temp(i, :) = c * S_i_total + best_pos;
        end

        % Bound handling, evaluation and best-solution update
        pop = pop_temp;
        for i = 1:n
            pop(i, :) = max(min(pop(i, :), ub), lb);
            current_fit = fobj(pop(i, :));
            if current_fit < best_fit
                best_pos = pop(i, :);
                best_fit = current_fit;
            end
        end

        convergence_curve(t) = best_fit;
    end
end

function o = S_func(r)
%S_FUNC  Social force function of GOA.
    f = 0.5; l = 1.5;
    o = f * exp(-r/l) - exp(-r);
end
