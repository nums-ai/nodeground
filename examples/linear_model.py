"""A small feature-only model for nodeground run."""
import torch
import torch.nn.functional as F

from nodeground.models import Model, ModelContext, ModelData, Predictions


class LinearModel(Model):
    def __init__(self, epochs=20, lr=0.01):
        self.epochs = epochs
        self.lr = lr

    def fit(self, data: ModelData, context: ModelContext):
        graph = data.graph.to(context.device)
        self.model = torch.nn.Linear(graph.x.shape[1], context.num_classes).to(graph.x.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            loss = F.cross_entropy(self.model(graph.x[graph.train_mask]),
                                   graph.y[graph.train_mask])
            loss.backward()
            optimizer.step()

    def predict(self, data: ModelData, context: ModelContext) -> Predictions:
        graph = data.graph.to(context.device)
        self.model.eval()
        with torch.no_grad():
            return Predictions(logits=self.model(graph.x))
