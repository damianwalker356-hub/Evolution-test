using System;
using System.Text;
using System.Collections.Generic;
using UnityEngine;

public class FeedForwardNetwork: IChromosomeEncodable<string>, IChromosomeEncodable<float[]> {

    public sealed class PolicyGradientSample {
        internal readonly float[] Inputs;
        internal readonly float[] Actions;
        public float Advantage { get; set; }

        internal PolicyGradientSample(float[] inputs, float[] actions) {
            Inputs = inputs;
            Actions = actions;
        }
    }

    private struct Constants {
        public static float MIN_WEIGHT = -3.0f;
        public static float MAX_WEIGHT = 3.0f;
    }

    public int NumberOfLayers { get { return layerSizes.Length; } }
    public int NumberOfInputs { get { return layerSizes[0]; } }
    public int NumberOfOutputs { get { return layerSizes[layerSizes.Length - 1]; } }

    public float[] Inputs { get; set; }

    private int[] layerSizes;

    private float[][][] weights;

    // Optimization
    private float[][] tempResults;
    private StringBuilder builder;

    
    private FeedForwardNetwork(int inputCount, int outputCount, NeuralNetworkSettings settings) {

        // Setup layerSizes
        int layerCount = settings.NumberOfIntermediateLayers + 2;
        this.layerSizes = new int[layerCount];
        this.layerSizes[0] = inputCount;
        this.layerSizes[layerCount - 1] = outputCount;
        for (int i = 1; i < layerCount - 1; i++) {
            layerSizes[i] = settings.NodesPerIntermediateLayer[i - 1];
        }

        this.Inputs = new float[inputCount];
    }

    public FeedForwardNetwork(
        int inputCount, 
        int outputCount, 
        NeuralNetworkSettings settings, 
        float[] weights
    ) : this(inputCount, outputCount, settings) {

        // Create weights arrays
        if (weights == null || weights.Length == 0) {
            SetupRandomWeights();
        } else {
            this.weights = WeightsFromFloatArray(weights);
        }
        
        InitializeTempResults();
    }

    public FeedForwardNetwork(
        int inputCount, 
        int outputCount, 
        NeuralNetworkSettings settings, 
        string encoded = ""
    ) : this(inputCount, outputCount, settings) {

        // Create weights arrays
        if (string.IsNullOrEmpty(encoded)) {
            SetupRandomWeights();            
        } else {
            // Decode Weights
            this.weights = WeightsFromBinaryString(encoded);
        }

        InitializeTempResults();
    }

    private void InitializeTempResults() {
        this.tempResults = new float[weights.Length][];
        for (int i = 0; i < weights.Length; i++) {
            int cols = weights[i][0].Length;
            this.tempResults[i] = new float[cols];
        }
    }

    private void SetupRandomWeights() {
        this.weights = new float[layerSizes.Length - 1][][];
        for (int i = 0; i < weights.Length; i++) {
            this.weights[i] = MatrixUtils.CreateRandomMatrix2D(
                layerSizes[i], layerSizes[i + 1], 
                Constants.MIN_WEIGHT, Constants.MAX_WEIGHT
            );
        }
    }

    public static void PopulateRandomWeights(float[] weights) {
        for (int i = 0; i < weights.Length; i++) {
            weights[i] = UnityEngine.Random.Range(Constants.MIN_WEIGHT, Constants.MAX_WEIGHT);
        }
    }
    
    public float[] CalculateOutputs() {

        float[] result = Inputs;

        for (int i = 0; i < weights.Length; i++) {

            float[][] layerWeights = weights[i];
            float[] tempResultVec = tempResults[i];

            result = MatrixUtils.MatrixProductTranspose(layerWeights, result, tempResultVec);
            ApplySigmoid(result);
        }

        return result;
    }

    public float[] SampleOutputs(float standardDeviation) {
        if (float.IsNaN(standardDeviation) || float.IsInfinity(standardDeviation) || standardDeviation <= 0f) {
            throw new ArgumentOutOfRangeException(nameof(standardDeviation));
        }

        var means = CalculateOutputs();
        var actions = new float[means.Length];
        for (int i = 0; i < means.Length; i++) {
            float firstRandom = Mathf.Max(UnityEngine.Random.value, 0.000001f);
            float secondRandom = UnityEngine.Random.value;
            float gaussian = Mathf.Sqrt(-2f * Mathf.Log(firstRandom))
                * Mathf.Cos(2f * Mathf.PI * secondRandom);
            actions[i] = Mathf.Clamp01(means[i] + standardDeviation * gaussian);
        }
        return actions;
    }

    public PolicyGradientSample CapturePolicyGradientSample(float[] actions) {
        if (actions == null || actions.Length != NumberOfOutputs) {
            throw new ArgumentException("The action count must match the network output count.", nameof(actions));
        }

        var inputCopy = new float[Inputs.Length];
        var actionCopy = new float[actions.Length];
        Array.Copy(Inputs, inputCopy, Inputs.Length);
        Array.Copy(actions, actionCopy, actions.Length);
        return new PolicyGradientSample(inputCopy, actionCopy);
    }

    public void TrainPolicyGradient(
        IList<PolicyGradientSample> samples,
        float standardDeviation,
        float learningRate
    ) {
        if (samples == null) {
            throw new ArgumentNullException(nameof(samples));
        }
        if (float.IsNaN(standardDeviation) || float.IsInfinity(standardDeviation) || standardDeviation <= 0f) {
            throw new ArgumentOutOfRangeException(nameof(standardDeviation));
        }
        if (float.IsNaN(learningRate) || float.IsInfinity(learningRate) || learningRate < 0f) {
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        }
        if (samples.Count == 0 || learningRate == 0f) {
            return;
        }

        var gradients = new float[weights.Length][][];
        for (int layer = 0; layer < weights.Length; layer++) {
            gradients[layer] = new float[weights[layer].Length][];
            for (int input = 0; input < weights[layer].Length; input++) {
                gradients[layer][input] = new float[weights[layer][input].Length];
            }
        }

        float sigmaSquared = standardDeviation * standardDeviation;
        float sampleScale = 1f / samples.Count;

        foreach (var sample in samples) {
            if (sample == null) {
                throw new ArgumentException("Policy-gradient samples cannot be null.", nameof(samples));
            }
            if (sample.Inputs.Length != NumberOfInputs || sample.Actions.Length != NumberOfOutputs) {
                throw new ArgumentException("A policy-gradient sample does not match the network dimensions.", nameof(samples));
            }
            if (float.IsNaN(sample.Advantage) || float.IsInfinity(sample.Advantage)) {
                throw new ArgumentException("Policy-gradient advantages must be finite.", nameof(samples));
            }

            var activations = new float[layerSizes.Length][];
            activations[0] = sample.Inputs;
            for (int layer = 0; layer < weights.Length; layer++) {
                var previous = activations[layer];
                var current = new float[layerSizes[layer + 1]];
                for (int output = 0; output < current.Length; output++) {
                    float weightedInput = 0f;
                    for (int input = 0; input < previous.Length; input++) {
                        weightedInput += previous[input] * weights[layer][input][output];
                    }
                    current[output] = Sigmoid(weightedInput);
                }
                activations[layer + 1] = current;
            }

            var deltas = new float[layerSizes.Length][];
            int outputLayer = layerSizes.Length - 1;
            deltas[outputLayer] = new float[layerSizes[outputLayer]];
            for (int output = 0; output < deltas[outputLayer].Length; output++) {
                float mean = activations[outputLayer][output];
                float policyGradient = sample.Advantage
                    * (sample.Actions[output] - mean) / sigmaSquared;
                policyGradient = Mathf.Clamp(policyGradient, -10f, 10f);
                deltas[outputLayer][output] = policyGradient
                    * mean * (1f - mean) * sampleScale;
            }

            for (int layer = outputLayer - 1; layer > 0; layer--) {
                deltas[layer] = new float[layerSizes[layer]];
                for (int node = 0; node < deltas[layer].Length; node++) {
                    float downstreamGradient = 0f;
                    for (int nextNode = 0; nextNode < deltas[layer + 1].Length; nextNode++) {
                        downstreamGradient += weights[layer][node][nextNode] * deltas[layer + 1][nextNode];
                    }
                    float activation = activations[layer][node];
                    deltas[layer][node] = downstreamGradient * activation * (1f - activation);
                }
            }

            for (int layer = 0; layer < weights.Length; layer++) {
                for (int input = 0; input < weights[layer].Length; input++) {
                    for (int output = 0; output < weights[layer][input].Length; output++) {
                        gradients[layer][input][output] += activations[layer][input] * deltas[layer + 1][output];
                    }
                }
            }
        }

        for (int layer = 0; layer < weights.Length; layer++) {
            for (int input = 0; input < weights[layer].Length; input++) {
                for (int output = 0; output < weights[layer][input].Length; output++) {
                    weights[layer][input][output] = Mathf.Clamp(
                        weights[layer][input][output] + learningRate * gradients[layer][input][output],
                        Constants.MIN_WEIGHT,
                        Constants.MAX_WEIGHT
                    );
                }
            }
        }
    }

    public string ToBinaryString() {
        
        if (builder == null)
			builder = new StringBuilder();
		else
			builder.Length = 0;

		if (NumberOfOutputs == 0) return "";

		for (int i = 0; i < weights.Length; i++) {

			ConversionUtils.MatrixToString(weights[i], builder);
		}

		return builder.ToString();
    }

    public float[] ToFloatArray() {

        int weightCount = GetTotalWeightCount();
        float[] allWeights = new float[weightCount];
        int weightIndex = 0;

        for (int i = 0; i < NumberOfLayers - 1; i++) {
            int rows = layerSizes[i];
			int cols = layerSizes[i+1];
            for (int row = 0; row < rows; row++) {
                for (int col = 0; col < cols; col++) {
                    allWeights[weightIndex] = this.weights[i][row][col];       
                    weightIndex++;
                }
            }
        }
        return allWeights;
    }

    private int GetTotalWeightCount() {
        int totalWeightCount = 0;
        for (int i = 0; i < NumberOfLayers - 1; i++) {
            totalWeightCount += this.weights[i].Length * this.weights[i][0].Length;
        }
        return totalWeightCount;
    }

    public static float Sigmoid(float x) {
		return (float)(1 / (1 + Math.Exp(-x)));
	}

    public static void ApplySigmoid(float[] vector) {
        for (int i = 0; i < vector.Length; i++) {
            vector[i] = Sigmoid(vector[i]);
        }
    }

    private float[][][] WeightsFromBinaryString(string encoded) {

        float[][][] matrices = new float[NumberOfLayers - 1][][];
		int strIndex = 0;
		// split the cromosome into the required sizes and turn the substrings into weight matrices.
		for (int i = 0; i < NumberOfLayers - 1; i++) {
			int rows = layerSizes[i];
			int cols = layerSizes[i+1];
			int substrLength = rows * cols * 32;

			matrices[i] = ConversionUtils.BinaryStringToMatrix(rows, cols, encoded, strIndex); 
            // Non Optimized equivalent calls
            // string substr = chromosome.Substring(strIndex, substrLength);
			//matrices[i] = MatrixFromString(rows, cols, substr); 

			strIndex += substrLength;
		}

		return matrices;
    }

    private float[][][] WeightsFromFloatArray(float[] weights) {

        float[][][] matrices = new float[NumberOfLayers - 1][][];
        int weightIndex = 0;

        for (int i = 0; i < NumberOfLayers - 1; i++) {
            int rows = layerSizes[i];
            int cols = layerSizes[i + 1];
            int weightsInMatrix = rows * cols;

            var matrix = new float[rows][];
            for (int row = 0; row < rows; row++) {
                matrix[row] = new float[cols];
                for (int col = 0; col < cols; col++) {
                    matrix[row][col] = weights[weightIndex];
                    weightIndex++;
                }
            }
            matrices[i] = matrix;
        }
        return matrices;
    }

    string IChromosomeEncodable<string>.ToChromosome() {
        return ToBinaryString();
    }

    float[] IChromosomeEncodable<float[]>.ToChromosome() {
        return ToFloatArray();
    }
}