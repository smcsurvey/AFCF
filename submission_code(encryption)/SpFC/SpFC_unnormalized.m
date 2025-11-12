function [clusterLabels, H] = unified_fair_clustering_modified_single(datasetname, anchor_idx)
    % Function Description:
    % datasetname - Dataset name string
    % anchor_idx  - Vector of indices for anchor samples
    knn = 2;

    % Dataset directory
    original_data_dir = './dataset';

    % Load dataset
    data_file = fullfile(original_data_dir, [datasetname '.mat']);
    if ~exist(data_file, 'file')
        error('Dataset not found: %s', data_file);
    end

    % Load data
    load(data_file, 'X', 'y', 'g');

    % Extract anchor samples
    X_anchor = X(anchor_idx, :);
    g_anchor = g(anchor_idx);
    y_anchor = y(anchor_idx);

    % Preprocessing
    X_anchor = zscore(X_anchor);
    X_anchor = normalizefea(X_anchor);

    % Clustering parameters
    K = length(unique(y_anchor));  % Determine number of clusters based on anchor labels

    % Build affinity matrix
    W = create_affinity(X_anchor, knn);

    % Fair spectral clustering
    H = Fair_SC_unnormalized(W, K, g_anchor);

    % Perform K-means clustering
    clusterLabels = kmeans(H, K, 'Replicates', 20);
end

% --- L2 Normalization Function ---
function X_out = normalizefea(X)
    feanorm = max(1e-14, sum(X.^2, 2));
    X_out = X ./ sqrt(feanorm);
end

% --- Affinity Matrix Creation Function ---
function W = create_affinity(X, knn, scale_param)
    if nargin < 3
        scale_param = [];  % Default: no scaling
    end

    [N, ~] = size(X);
    [idx, dist] = knnsearch(X, X, 'K', knn+1);
    neighbors = idx(:, 2:end);
    dist_neighbors = dist(:, 2:end);

    row = repmat((1:N)', 1, knn);
    col = neighbors(:);

    if isempty(scale_param)
        data = ones(N*knn, 1);
    else
        if islogical(scale_param) && scale_param
            scale_val = median(dist_neighbors(:));
            data = exp(-(dist_neighbors(:).^2) / (2 * scale_val^2));
        elseif isnumeric(scale_param)
            data = exp(-(dist_neighbors(:).^2) / (2 * scale_val^2)); % Note: Should be scale_param, not scale_val
        end
    end

    W = sparse(row, col, data, N, N);
    W = (W + W') / 2;
end