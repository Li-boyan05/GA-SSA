function [gBestScore, Convergence_curve] = PSO_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%PSO_ALGORITHM  Particle Swarm Optimization (PSO) baseline, original 1995 form.
%   [gBestScore, Convergence_curve] = PSO_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Uses c1 = c2 = 2 and no inertia decay (w = 1), with velocity clamping
%   at 10% of the search range.
%   See GA_SSA_Algorithm for the common input/output interface.

    % --- Parameters (original PSO) ---
    c1 = 2.0;               % cognitive coefficient
    c2 = 2.0;               % social coefficient
    w = 1.0;                % the original PSO has no inertia weight (equivalent to w = 1)

    % Velocity limits
    Vmax = 0.1 * (ub - lb);
    Vmin = -Vmax;

    if isscalar(lb), lb = ones(1, dim) * lb; ub = ones(1, dim) * ub; end

    % --- Initialization ---
    X = init_pop;
    V = zeros(n, dim);
    pBestPos = X;
    pBestScore = zeros(1, n);
    Convergence_curve = zeros(1, iter);

    for i = 1:n
        pBestScore(i) = fobj(X(i, :));
    end
    [gBestScore, gIdx] = min(pBestScore);
    gBestPos = pBestPos(gIdx, :);
    Convergence_curve(1) = gBestScore;

    % --- Main loop ---
    for t = 2:iter
        for i = 1:n
            r1 = rand(1, dim);
            r2 = rand(1, dim);

            V(i, :) = w * V(i, :) + ...
                      c1 * r1 .* (pBestPos(i, :) - X(i, :)) + ...
                      c2 * r2 .* (gBestPos - X(i, :));

            V(i, :) = max(min(V(i, :), Vmax), Vmin);

            % Position update
            X(i, :) = X(i, :) + V(i, :);
            X(i, :) = max(min(X(i, :), ub), lb);

            currentFitness = fobj(X(i, :));

            if currentFitness < pBestScore(i)
                pBestScore(i) = currentFitness;
                pBestPos(i, :) = X(i, :);
            end

            if currentFitness < gBestScore
                gBestScore = currentFitness;
                gBestPos = X(i, :);
            end
        end
        Convergence_curve(t) = gBestScore;
    end
end
