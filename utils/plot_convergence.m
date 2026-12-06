function fig = plot_convergence(curves, names, runs)
%PLOT_CONVERGENCE  Mean convergence curves of every algorithm on every function.
%   fig = plot_convergence(curves, names, runs)
%     curves  nAlg-by-nFunc-by-iter array of mean best-so-far values
%     names   1-by-nAlg cell array of algorithm names (legend)
%     runs    number of independent runs behind each mean (title)

    [nAlg, nFunc, iter] = size(curves);

    fig = figure('Name', 'Convergence', 'Color', 'w', 'Position', [50 50 1600 950]);
    nCols = 4 + 2 * (nFunc > 12);
    nRows = ceil(nFunc / nCols);
    tlo = tiledlayout(nRows, nCols, 'TileSpacing', 'tight', 'Padding', 'compact');
    colors = lines(nAlg);

    for f = 1:nFunc
        ax = nexttile;
        hold(ax, 'on'); box(ax, 'on');
        set(ax, 'FontName', 'Times New Roman', 'FontSize', 7);

        y = reshape(curves(:, f, :), nAlg, iter);
        h = gobjects(1, nAlg);
        for a = 1:nAlg
            h(a) = plot(ax, 1:iter, y(a, :), 'Color', colors(a, :), 'LineWidth', 1.5);
        end

        % Axis limits with a small margin
        margin = 0.06 * iter;
        xlim(ax, [1 - margin, iter + margin]);
        yMin = min(y(:)); yMax = max(y(:));
        if all(isfinite([yMin, yMax]))
            yRange = yMax - yMin;
            if yRange == 0, yRange = 1; end
            ylim(ax, [yMin - 0.1 * yRange, yMax + 0.05 * yRange]);
        end

        % Scientific notation on the y axis
        absMax = max(abs(y(:)));
        if isfinite(absMax) && absMax > 0
            ax.YAxis.Exponent = floor(log10(absMax));
        end
        ytickformat(ax, '%.1f');

        title(ax, sprintf('F%d', f), 'FontWeight', 'bold', 'FontSize', 10);
        grid(ax, 'on');
        set(ax, 'GridLineStyle', ':', 'GridAlpha', 0.4);

        if mod(f - 1, nCols) == 0, ylabel(ax, 'Fitness'); end
        if f > nFunc - nCols, xlabel(ax, 'Iteration'); end
        if f == 1
            legend(ax, h, names, 'Box', 'off', 'FontSize', 7, 'Location', 'northeast');
        end
    end

    title(tlo, sprintf('Mean convergence curves (%d runs)', runs), ...
        'FontSize', 14, 'FontWeight', 'bold', 'FontName', 'Times New Roman');
end
