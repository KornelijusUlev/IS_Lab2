% IS-Lab2: MLP 1-6-1, tanh hidden layer, linear output, Backpropagation

clear; clc; close all;

%% Data
x = 0.1:1/22:1;
d = ((1 + 0.6*sin(2*pi*x/0.7)) + 0.3*sin(2*pi*x)) / 2;
N = numel(x);

%% Network parameters
rng(1);
nH  = 6;                % number of hidden neurons
eta = 0.1;              % learning rate
maxIterations = 20;
targetMSE = 1e-4;

w1 = randn(nH,1);
b1 = randn(nH,1);
w2 = randn(1,nH);
b2 = randn(1);

%% Training (Backpropagation)
mseHist = zeros(maxIterations,1);
for iteration = 1:maxIterations
    for n = randperm(N)
        % forward pass
        v1 = w1*x(n) + b1;
        y1 = tanh(v1);
        y  = w2*y1 + b2;

        e = d(n) - y;

        % local gradients
        delta2 = e;                             % linear: f'(v) = 1
        delta1 = (1 - y1.^2) .* (w2' * delta2); % tanh'(v) = 1 - tanh(v)^2

        % weight update
        w2 = w2 + eta * delta2 * y1';
        b2 = b2 + eta * delta2;
        w1 = w1 + eta * delta1 * x(n);
        b1 = b1 + eta * delta1;
    end

    Y = w2*tanh(w1*x + b1) + b2;
    mseHist(iteration) = mean((d - Y).^2);
    if mseHist(iteration) < targetMSE
        break;
    end
end
mseHist = mseHist(1:iteration);
fprintf('Training finished after %d iterations, MSE = %.2e\n', iteration, mseHist(end));

%% Testing
xt = 0:0.005:1;
Yt = w2*tanh(w1*xt + b1) + b2;

%% Plots
figure;
subplot(2,1,1);
plot(x, d, 'bo', 'MarkerFaceColor','b'); hold on;
plot(xt, Yt, 'r-', 'LineWidth', 1.5);
plot(x, w2*tanh(w1*x + b1) + b2, 'rx', 'MarkerSize', 8);
grid on; xlabel('x'); ylabel('y');
legend('Desired response d', 'Network output', 'Network output at training points', ...
    'Location', 'best');
title(sprintf('MLP 1-%d-1 approximation', nH));

subplot(2,1,2);
semilogy(mseHist, 'LineWidth', 1.2); grid on;
xlabel('Iteration'); ylabel('MSE'); title('Training error');
