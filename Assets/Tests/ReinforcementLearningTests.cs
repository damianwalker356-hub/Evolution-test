using NUnit.Framework;

public class ReinforcementLearningTests {

    [TestCase(1f, true)]
    [TestCase(-1f, false)]
    public void PolicyGradientMovesThePolicyInTheAdvantageDirection(float advantage, bool shouldIncreaseOutput) {
        var network = new FeedForwardNetwork(
            inputCount: 1,
            outputCount: 1,
            settings: new NeuralNetworkSettings(new int[0]),
            weights: new float[] { 0f }
        );
        network.Inputs[0] = 1f;
        var sample = network.CapturePolicyGradientSample(new float[] { 0.8f });
        sample.Advantage = advantage;

        network.TrainPolicyGradient(
            new FeedForwardNetwork.PolicyGradientSample[] { sample },
            standardDeviation: 0.15f,
            learningRate: 0.01f
        );

        if (shouldIncreaseOutput) {
            Assert.Greater(network.CalculateOutputs()[0], 0.5f);
        } else {
            Assert.Less(network.CalculateOutputs()[0], 0.5f);
        }
    }
}
