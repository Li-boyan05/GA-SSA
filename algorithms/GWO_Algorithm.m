function [Alpha_score, Convergence_curve] = GWO_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%GWO_ALGORITHM  Grey Wolf Optimizer (GWO) baseline.
%   [Alpha_score, Convergence_curve] = GWO_Algorithm(init_pop, fobj, lb, ub, dim, n, iter)
%
%   Standard GWO: wolves move toward the alpha, beta and delta wolves with
%   a coefficient a that decreases linearly from 2 to 0.
%   See GA_SSA_Algorithm for the common input/output interface.

    % --- Leader initialization ---
    Alpha_pos = zeros(1, dim);
    Alpha_score = inf;

    Beta_pos = zeros(1, dim);
    Beta_score = inf;

    Delta_pos = zeros(1, dim);
    Delta_score = inf;

    % Expand scalar bounds to vectors
    if isscalar(lb)
        lb = ones(1, dim) * lb;
        ub = ones(1, dim) * ub;
    end

    % Start from the shared initial population
    Positions = init_pop;
    Convergence_curve = zeros(1, iter);

    % --- Main loop ---
    for l = 1:iter
        for i = 1:size(Positions, 1)
            % Bound handling
            Positions(i, :) = max(min(Positions(i, :), ub), lb);

            % Fitness evaluation
            fitness = fobj(Positions(i, :));

            % Update alpha, beta and delta
            if fitness < Alpha_score
                Alpha_score = fitness;
                Alpha_pos = Positions(i, :);
            elseif fitness > Alpha_score && fitness < Beta_score
                Beta_score = fitness;
                Beta_pos = Positions(i, :);
            elseif fitness > Alpha_score && fitness > Beta_score && fitness < Delta_score
                Delta_score = fitness;
                Delta_pos = Positions(i, :);
            end
        end

        % Coefficient a decreases linearly from 2 to 0
        a = 2 - l * (2 / iter);

        % Position update
        for i = 1:size(Positions, 1)
            for j = 1:size(Positions, 2)

                % Move toward alpha
                r1 = rand(); r2 = rand();
                A1 = 2 * a * r1 - a;
                C1 = 2 * r2;
                D_alpha = abs(C1 * Alpha_pos(j) - Positions(i, j));
                X1 = Alpha_pos(j) - A1 * D_alpha;

                % Move toward beta
                r1 = rand(); r2 = rand();
                A2 = 2 * a * r1 - a;
                C2 = 2 * r2;
                D_beta = abs(C2 * Beta_pos(j) - Positions(i, j));
                X2 = Beta_pos(j) - A2 * D_beta;

                % Move toward delta
                r1 = rand(); r2 = rand();
                A3 = 2 * a * r1 - a;
                C3 = 2 * r2;
                D_delta = abs(C3 * Delta_pos(j) - Positions(i, j));
                X3 = Delta_pos(j) - A3 * D_delta;

                % New position: mean of the three guided moves
                Positions(i, j) = (X1 + X2 + X3) / 3;
            end
        end

        Convergence_curve(l) = Alpha_score;
    end
end
