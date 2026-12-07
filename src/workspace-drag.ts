export type WorkspaceTab = "chat" | "logs";
export const workspaceDragType = "application/x-strata-workspace-tab";
const dragPrefix = "strata-workspace-tab:";
export function hasWorkspaceDrag(data: DataTransfer) {
  return (
    data.types.includes(workspaceDragType) || data.types.includes("text/plain")
  );
}
export function readWorkspaceDrag(data: DataTransfer): WorkspaceTab | null {
  const custom = data.getData(workspaceDragType);
  const plain = data.getData("text/plain");
  const value =
    custom ||
    (plain.startsWith(dragPrefix) ? plain.slice(dragPrefix.length) : "");
  return value === "chat" || value === "logs" ? value : null;
}
export function startWorkspaceDrag(data: DataTransfer, tab: WorkspaceTab) {
  data.setData(workspaceDragType, tab);
  data.setData("text/plain", dragPrefix + tab);
  data.effectAllowed = "move";
}
