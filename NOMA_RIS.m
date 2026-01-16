%% DL-CERIS: Deep Learning-Based Adaptive Control for Channel Estimation and RIS Optimization in NOMA-6G Networks .m

% Compare DL estimator (Fully Connected DNN) with LS, LMMSE (ridge), and CNN
% in an RIS-aided NOMA setup (K=2). Trains DL on simulated pilot data.
% Requirements: Deep Learning Toolbox. Communications Toolbox optional.
% MATLAB version R2024a
%Authors: Emad A. Hussien 1, Amal Ibrahim Nasser2, Musab T. S. Al-Kaltakchi3
% Contact: amalalshemmiri@uomustansiriyah.edu.iq;
% Copyright (c) 2026, All rights reserved.


clear; close all; clc;
rng(0);

%% --------------------------
% System / simulation params
%% --------------------------
M = 4;               % BS antennas
N_RIS = 32;          % RIS elements (reduced for speed)
K = 2;               % users
Tp = 32;             % pilot length (time samples)
Ntrain = 2000;       % number of training samples (channel realizations)
Nval = 500;          % validation samples
Ns = 4e3;            % data symbols for BER per SNR
SNR_dB = 0:4:24;     % SNR range for evaluation
modOrder = 4;        % QPSK
useCommsToolbox = license('test','communications_toolbox');

% DL training hyperparams (small networks for demonstration)
epochs = 20;
miniBatch = 64;
learnRate = 1e-3;

% Power allocation for NOMA: alpha(1)>=alpha(2)
alpha = [0.8; 0.2]; sqrt_p = sqrt(alpha);

%% --------------------------
% Generate dataset for DL training
% For each sample: random channels H_direct, G, Hr, and compute H_eff and pilots Y_p
%% --------------------------
fprintf('Generating dataset (Ntrain=%d, Nval=%d)...\n', Ntrain, Nval);
N_total = Ntrain + Nval;
H_eff_all = zeros(M, K, N_total);
Y_p_all = zeros(Tp, K, N_total);  % pilot observations (Tp x K)
pilotSymbols = generate_pilots(Tp, M, modOrder, useCommsToolbox); % Tp x M (fixed across samples)

% We'll pick a moderate SNR for training dataset (so network learns reasonable mapping)
trainSNRdB = 10;
noiseVar_train = 1/(10^(trainSNRdB/10));
sigma_train = sqrt(noiseVar_train/2);

for n = 1:N_total
    % Generate channels (Rayleigh)
    H_direct = (randn(M,K) + 1j*randn(M,K))/sqrt(2);
    G = (randn(N_RIS, M) + 1j*randn(N_RIS, M))/sqrt(2);
    Hr = (randn(N_RIS, K) + 1j*randn(N_RIS, K))/sqrt(2);
    % Random RIS phases (we can keep same random each sample)
    theta = rand(N_RIS,1)*2*pi;
    Theta = diag(exp(1j*theta));
    H_eff = zeros(M, K);
    for k = 1:K
        H_eff(:,k) = (Hr(:,k)' * Theta * G).'; % Mx1
    end
    H_eff = H_eff + H_direct;  % add direct link
    H_eff_all(:,:,n) = H_eff;
    % Received pilots: Y = X * H_eff + N   -> Tp x K
    noise_p = sigma_train*(randn(Tp,K) + 1j*randn(Tp,K));
    Y_p = pilotSymbols * H_eff + noise_p; % Tp x K
    Y_p_all(:,:,n) = Y_p;
end

% Prepare DL inputs/targets in real-valued form
% Input: pilot observations Y_p (Tp x K complex) -> stack real/imag channels
% But easier: treat per-user estimation; network input will be Tp x M pilots and Tp x 1 observations?
% We'll let network learn mapping: input = flattened real/imag of (pilotSymbols' * Y_p) or directly vec(Y_p)
% Simpler: input = vectorized real&imag of Y_p (Tp*K*2), target = real&imag of H_eff (M*K*2)

X = zeros(N_total, Tp*K*2);
T = zeros(N_total, M*K*2);
for n = 1:N_total
    Yp = Y_p_all(:,:,n); Hf = H_eff_all(:,:,n);
    X(n,:) = [real(Yp(:)); imag(Yp(:))]';
    T(n,:) = [real(Hf(:)); imag(Hf(:))]';
end

% Split training/validation
Xtrain = X(1:Ntrain,:); Ttrain = T(1:Ntrain,:);
Xval = X(Ntrain+1:end,:); Tval = T(Ntrain+1:end,:);

%% --------------------------
% Define and train Fully Connected DNN (estimator)
%% --------------------------
fprintf('Training Fully Connected DNN...\n');
inputSize = size(Xtrain,2);
outputSize = size(Ttrain,2);

layersDNN = [
    featureInputLayer(inputSize,'Normalization','zscore','Name','input')
    fullyConnectedLayer(1024,'Name','fc1')
    reluLayer('Name','r1')
    fullyConnectedLayer(512,'Name','fc2')
    reluLayer('Name','r2')
    fullyConnectedLayer(256,'Name','fc3')
    reluLayer('Name','r3')
    fullyConnectedLayer(outputSize,'Name','out')
    regressionLayer('Name','reg')];

options = trainingOptions('adam', ...
    'InitialLearnRate',learnRate, ...
    'MaxEpochs',epochs, ...
    'MiniBatchSize',miniBatch, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{Xval,Tval}, ...
    'Verbose',false, ...
    'Plots','training-progress');

% Train DNN (this may take time depending on machine)
netDNN = trainNetwork(Xtrain, Ttrain, layersDNN, options);

%% --------------------------
% Define and train CNN (treat Y_p as Tp x K "image" with 2 channels real/imag)
%% --------------------------
fprintf('Training CNN estimator...\n');
% Prepare CNN inputs: Tp x K x 2 x Ntrain tensors
Xcnn = zeros(Tp, K, 2, Ntrain);
XcnnVal = zeros(Tp, K, 2, Nval);
for n = 1:Ntrain
    Yp = Y_p_all(:,:,n);
    Xcnn(:,:,1,n) = real(Yp);
    Xcnn(:,:,2,n) = imag(Yp);
end
for n = 1:Nval
    Yp = Y_p_all(:,:,Ntrain + n);
    XcnnVal(:,:,1,n) = real(Yp);
    XcnnVal(:,:,2,n) = imag(Yp);
end
% Targets for CNN: same Ttrain, but reshape to [M*K*2]
Tcnn = Ttrain; TcnnVal = Tval;

layersCNN = [
    imageInputLayer([Tp K 2],'Normalization','zscore','Name','in')
    convolution2dLayer([3 3],32,'Padding','same','Name','conv1')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','r1')
    convolution2dLayer([3 3],64,'Padding','same','Name','conv2')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','r2')
    fullyConnectedLayer(512,'Name','fc1')
    reluLayer('Name','r3')
    fullyConnectedLayer(outputSize,'Name','fc_out')
    regressionLayer('Name','reg')];

optionsCNN = trainingOptions('adam', ...
    'InitialLearnRate',learnRate, ...
    'MaxEpochs',epochs, ...
    'MiniBatchSize',miniBatch, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{XcnnVal, TcnnVal}, ...
    'Verbose',false, ...
    'Plots','training-progress');

% Convert data to datastore format expected by trainNetwork for CNN:
dsX = arrayDatastore(Xcnn,'IterationDimension',4);
dsT = arrayDatastore(Tcnn,'IterationDimension',1);
dsTrain = combine(dsX, dsT);

dsXval = arrayDatastore(XcnnVal,'IterationDimension',4);
dsTval = arrayDatastore(TcnnVal,'IterationDimension',1);
dsVal = combine(dsXval, dsTval);

netCNN = trainNetwork(dsTrain, layersCNN, optionsCNN);

%% --------------------------
% Evaluation across SNRs: compare LS, LMMSE (ridge), DNN, CNN
%% --------------------------
fprintf('Evaluation across SNRs...\n');
NMSE_ls = zeros(length(SNR_dB),1);
NMSE_ridge = zeros(length(SNR_dB),1);
NMSE_dnn = zeros(length(SNR_dB),1);
NMSE_cnn = zeros(length(SNR_dB),1);

BER_ls = zeros(length(SNR_dB),K);
BER_ridge = zeros(length(SNR_dB),K);
BER_dnn = zeros(length(SNR_dB),K);
BER_cnn = zeros(length(SNR_dB),K);

% Fixed pilotSymbols used earlier
for si = 1:length(SNR_dB)
    snr = 10^(SNR_dB(si)/10);
    noiseVar = 1/snr; sigma = sqrt(noiseVar/2);
    % simulate a fresh channel realization for BER test
    % We'll average over multiple channel realizations to get stable BER/NMSE
    NtestSamples = 200; % number of random channels to average
    nmse_ls_vec = zeros(NtestSamples,1);
    nmse_ridge_vec = zeros(NtestSamples,1);
    nmse_dnn_vec = zeros(NtestSamples,1);
    nmse_cnn_vec = zeros(NtestSamples,1);
    ber_ls_acc = zeros(NtestSamples,K);
    ber_ridge_acc = zeros(NtestSamples,K);
    ber_dnn_acc = zeros(NtestSamples,K);
    ber_cnn_acc = zeros(NtestSamples,K);
    for n = 1:NtestSamples
        % generate new channels & RIS
        H_direct = (randn(M,K) + 1j*randn(M,K))/sqrt(2);
        G = (randn(N_RIS, M) + 1j*randn(N_RIS, M))/sqrt(2);
        Hr = (randn(N_RIS, K) + 1j*randn(N_RIS, K))/sqrt(2);
        theta = rand(N_RIS,1)*2*pi; Theta = diag(exp(1j*theta));
        H_eff = zeros(M,K);
        for k = 1:K
            H_eff(:,k) = (Hr(:,k)' * Theta * G).';
        end
        H_eff = H_eff + H_direct;
        % Generate pilots reception at current SNR
        noise_p = sigma*(randn(Tp,K) + 1j*randn(Tp,K));
        Yp = pilotSymbols * H_eff + noise_p; % Tp x K
        
        % LS estimator:
        H_ls = pinv(pilotSymbols) * Yp;   % M x K

        % LMMSE/Ridge estimator (we use regularized LS): H_ridge = (X'X + sigma^2 I)^(-1) X' Y
        XX = pilotSymbols' * pilotSymbols; % M x M
        H_ridge = (XX + noiseVar * eye(M)) \ (pilotSymbols' * Yp); % M x K

        % DNN estimator: input vectorized Yp real/imag
        x_in = [real(Yp(:)); imag(Yp(:))]'; % 1 x (Tp*K*2)
        h_dnn_vec = predict(netDNN, x_in); % 1 x (M*K*2)
        H_dnn = reshape(h_dnn_vec(1:M*K), M, K) + 1j*reshape(h_dnn_vec(M*K+1:end), M, K);

        % CNN estimator: prepare input shape Tp x K x 2 x 1
        Xc = zeros(Tp, K, 2, 1);
        Xc(:,:,1,1) = real(Yp);
        Xc(:,:,2,1) = imag(Yp);
        h_cnn_vec = predict(netCNN, Xc); % 1 x (M*K*2)
        H_cnn = reshape(h_cnn_vec(1:M*K), M, K) + 1j*reshape(h_cnn_vec(M*K+1:end), M, K);

        % NMSEs
        nmse_ls_vec(n) = norm(H_ls - H_eff,'fro')^2 / norm(H_eff,'fro')^2;
        nmse_ridge_vec(n) = norm(H_ridge - H_eff,'fro')^2 / norm(H_eff,'fro')^2;
        nmse_dnn_vec(n) = norm(H_dnn - H_eff,'fro')^2 / norm(H_eff,'fro')^2;
        nmse_cnn_vec(n) = norm(H_cnn - H_eff,'fro')^2 / norm(H_eff,'fro')^2;

        % --- Now simulate data transmission & detection for BER ---
        % Prepare Ns symbols:
        Ns_batch = Ns;
        if useCommsToolbox
            tx_idx = randi([0 modOrder-1], Ns_batch, K);
            Ssym = pskmod(tx_idx, modOrder, pi/modOrder);
        else
            % custom QPSK:
            Ssym = qpsk_random(Ns_batch,K);
            tx_idx = qpsk_symbol_to_idx(Ssym);
        end

        % Precoder: MRT on estimated channel per method
        W_ls = zeros(M,K); W_ridge=zeros(M,K); W_dnn=zeros(M,K); W_cnn=zeros(M,K);
        for k2 = 1:K
            if norm(H_ls(:,k2))>0, W_ls(:,k2)=H_ls(:,k2)/norm(H_ls(:,k2)); end
            if norm(H_ridge(:,k2))>0, W_ridge(:,k2)=H_ridge(:,k2)/norm(H_ridge(:,k2)); end
            if norm(H_dnn(:,k2))>0, W_dnn(:,k2)=H_dnn(:,k2)/norm(H_dnn(:,k2)); end
            if norm(H_cnn(:,k2))>0, W_cnn(:,k2)=H_cnn(:,k2)/norm(H_cnn(:,k2)); end
        end

        % Build transmit signals (M x Ns)
        X_ls = W_ls * (diag(sqrt_p) * Ssym.');
        X_ridge = W_ridge * (diag(sqrt_p) * Ssym.');
        X_dnn = W_dnn * (diag(sqrt_p) * Ssym.');
        X_cnn = W_cnn * (diag(sqrt_p) * Ssym.');

        % Received at users: Y = H_eff' * X + noise  -> K x Ns
        noise_data = sigma * (randn(K, Ns_batch) + 1j*randn(K, Ns_batch));
        Y_ls = H_eff.' * X_ls + noise_data;
        Y_ridge = H_eff.' * X_ridge + sigma.*(randn(K,Ns_batch)+1j*randn(K,Ns_batch));
        Y_dnn = H_eff.' * X_dnn + sigma.*(randn(K,Ns_batch)+1j*randn(K,Ns_batch));
        Y_cnn = H_eff.' * X_cnn + sigma.*(randn(K,Ns_batch)+1j*randn(K,Ns_batch));

        % Detection: simple matched filter + SIC for K=2
        % We'll follow same SIC order: order by channel norm (true channel)
        [~, order_idx] = sort(vecnorm(H_eff), 'ascend'); w_idx = order_idx(1); s_idx = order_idx(2);

        % Function to perform detection given Y and estimated H used for combiner (H_est)
        det_ls = perform_sic_detection(Y_ls, W_ls, H_ls, sqrt_p, Ssym, useCommsToolbox, modOrder);
        det_ridge = perform_sic_detection(Y_ridge, W_ridge, H_ridge, sqrt_p, Ssym, useCommsToolbox, modOrder);
        det_dnn = perform_sic_detection(Y_dnn, W_dnn, H_dnn, sqrt_p, Ssym, useCommsToolbox, modOrder);
        det_cnn = perform_sic_detection(Y_cnn, W_cnn, H_cnn, sqrt_p, Ssym, useCommsToolbox, modOrder);

        % Compute BER per user
        tx_idx_local = tx_idx; % Ns x K
        for kk = 1:K
            ber_ls_acc(n,kk) = mean(det_ls(:,kk) ~= tx_idx_local(:,kk));
            ber_ridge_acc(n,kk) = mean(det_ridge(:,kk) ~= tx_idx_local(:,kk));
            ber_dnn_acc(n,kk) = mean(det_dnn(:,kk) ~= tx_idx_local(:,kk));
            ber_cnn_acc(n,kk) = mean(det_cnn(:,kk) ~= tx_idx_local(:,kk));
        end
    end
    % Average over test samples
    NMSE_ls(si) = mean(nmse_ls_vec);
    NMSE_ridge(si) = mean(nmse_ridge_vec);
    NMSE_dnn(si) = mean(nmse_dnn_vec);
    NMSE_cnn(si) = mean(nmse_cnn_vec);
    BER_ls(si,:) = mean(ber_ls_acc,1);
    BER_ridge(si,:) = mean(ber_ridge_acc,1);
    BER_dnn(si,:) = mean(ber_dnn_acc,1);
    BER_cnn(si,:) = mean(ber_cnn_acc,1);

    fprintf('SNR=%2d dB: NMSE [LS %.3e, Ridge %.3e, DNN %.3e, CNN %.3e] \n', SNR_dB(si), NMSE_ls(si), NMSE_ridge(si), NMSE_dnn(si), NMSE_cnn(si));
end

%% --------------------------
% Plot results
%% --------------------------
figure; semilogy(SNR_dB, NMSE_ls, '-o','LineWidth',1.4); hold on;
semilogy(SNR_dB, NMSE_ridge, '-s','LineWidth',1.4);
semilogy(SNR_dB, NMSE_dnn, '-d','LineWidth',1.4);
semilogy(SNR_dB, NMSE_cnn, '-^','LineWidth',1.4);
grid on; xlabel('SNR (dB)'); ylabel('NMSE'); legend('LS','LMMSE(ridge)','DNN','CNN'); title('Channel Estimation NMSE');

figure;
semilogy(SNR_dB, BER_ls(:,1), '-o','LineWidth',1.2); hold on;
semilogy(SNR_dB, BER_ridge(:,1), '-s','LineWidth',1.2);
semilogy(SNR_dB, BER_dnn(:,1), '-d','LineWidth',1.2);
semilogy(SNR_dB, BER_cnn(:,1), '-^','LineWidth',1.2);
grid on; xlabel('SNR (dB)'); ylabel('BER'); legend('LS','LMMSE(ridge)','DNN','CNN'); title('BER (User 1)');

figure;
semilogy(SNR_dB, BER_ls(:,2), '-o','LineWidth',1.2); hold on;
semilogy(SNR_dB, BER_ridge(:,2), '-s','LineWidth',1.2);
semilogy(SNR_dB, BER_dnn(:,2), '-d','LineWidth',1.2);
semilogy(SNR_dB, BER_cnn(:,2), '-^','LineWidth',1.2);
grid on; xlabel('SNR (dB)'); ylabel('BER'); legend('LS','LMMSE(ridge)','DNN','CNN'); title('BER (User 2)');

%% --------------------------
% Helper functions (nested for readability)
%% --------------------------
function pilots = generate_pilots(Tp, M, modOrder, useComms)
    if useComms
        idx = randi([0 modOrder-1], Tp, M);
        pilots = pskmod(idx, modOrder, pi/modOrder);
    else
        pilots = qpsk_random(Tp, M);
    end
end

function S = qpsk_random(Ns,K)
    % custom QPSK matrix Ns x K
    S = zeros(Ns,K);
    for kk=1:K
        bits = randi([0 1], Ns, 2);
        S(:,kk) = (1/sqrt(2))*((1-2*bits(:,1)) + 1j*(1-2*bits(:,2)));
    end
end

function idxMat = qpsk_symbol_to_idx(S)
    [Ns,K] = size(S);
    idxMat = zeros(Ns,K);
    for k=1:K
        idxMat(:,k) = qpsk_demod_custom(S(:,k));
    end
end

function idx = qpsk_demod_custom(rx)
    Ns = length(rx);
    idx = zeros(Ns,1);
    for n=1:Ns
        r = rx(n);
        b0 = real(r) < 0;
        b1 = imag(r) < 0;
        if b0==0 && b1==0, idx(n)=0; end
        if b0==0 && b1==1, idx(n)=1; end
        if b0==1 && b1==0, idx(n)=2; end
        if b0==1 && b1==1, idx(n)=3; end
    end
end

function detected = perform_sic_detection(Y, W, H_est, sqrt_p, Strue, useComms, modOrder)
    % Y: K x Ns (received)
    % W: M x K precoder used
    % H_est: M x K used for combining (est)
    % sqrt_p: Kx1
    % Strue: Ns x K transmitted symbols (complex)
    Ns = size(Y,2); Kloc = size(Y,1);
    detected = zeros(Ns, Kloc);
    % choose combining per user: matched filter using H_est
    combs = zeros(Kloc, size(W,1));
    for kk = 1:Kloc
        hke = H_est(:,kk);
        if norm(hke) == 0
            combs(kk,:) = zeros(1,size(W,1));
        else
            combs(kk,:) = (hke'/(hke'*hke)); % 1 x M
        end
    end
    % decoding order by true channel norm would be ideal, but we decode in assumed NOMA order:
    % We'll attempt to decode weak first (index 1), then strong (index 2) as typical.
    weak = 1; strong = 2;
    % decode weak user directly:
    r_w = combs(weak,:) * (W * (diag(sqrt_p) * Strue.')) + zeros(1,Ns); % approximate obs (no extra noise here, Y already contains noise)
    % adjust: better to reconstruct from Y: use Y(weak,:) directly (since Y=H_eff'*X+noise)
    % But for simplicity, demodulate using comb output:
    % We instead extract the received signal at weak receiver from Y (row weak)
    r_w = Y(weak,:);
    if useComms
        det_w_idx = pskdemod(r_w.', modOrder, pi/modOrder);
    else
        det_w_idx = qpsk_demod_custom(r_w.');
    end
    detected(:,weak) = det_w_idx;
    % Now reconstruct weak user's contribution to subtract for strong user
    if useComms
        s_hat_w = pskmod(det_w_idx, modOrder, pi/modOrder).';
    else
        s_hat_w = qpsk_mod_custom(det_w_idx).';
    end
    X_w_hat = W(:,weak) * (sqrt_p(weak) * s_hat_w.');  % transpose to match
    % Received raw at strong user:
    r_s_row = Y(strong,:); % 1 x Ns (includes both signals)
    % Subtract contribution projected to strong user using estimated combiner of strong
    % For simplicity use: r_s_after = r_s_row - (H_est(:,strong)' * X_w_hat)
    % Compute projection of reconstructed weak onto strong receiver:
    proj = (H_est(:,strong)' * X_w_hat); % 1 x Ns
    r_s_after = r_s_row - proj;
    if useComms
        det_s_idx = pskdemod(r_s_after.' , modOrder, pi/modOrder);
    else
        det_s_idx = qpsk_demod_custom(r_s_after.');
    end
    detected(:,strong) = det_s_idx;
end

function sym = qpsk_mod_custom(idx_vec)
    Ns = length(idx_vec);
    sym = zeros(1,Ns);
    for n = 1:Ns
        idx = idx_vec(n);
        switch idx
            case 0, s = (1 + 1j)/sqrt(2);
            case 1, s = (1 - 1j)/sqrt(2);
            case 2, s = (-1 + 1j)/sqrt(2);
            case 3, s = (-1 - 1j)/sqrt(2);
            otherwise, s = 0;
        end
        sym(n) = s;
    end
end
