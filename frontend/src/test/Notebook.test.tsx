import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { sendChat } from "../api/client";
import type { GameView, PublicResultClaimRecord } from "../api/types";
import { COPanel } from "../components/panels/COPanel";
import { useGameStore } from "../state/gameStore";
import { makeView } from "./fixtures/gameView";

vi.mock("../api/client", () => ({ sendChat: vi.fn() }));

const claim: PublicResultClaimRecord = {
  day: 1, claimant_id: "p1", result_type: "seer", target_id: "p2",
  is_werewolf: false, source_message_id: "m1",
};

function notebook(data: Partial<GameView>) {
  useGameStore.setState({ sessionId: "s1", view: makeView(data) });
  const onMessage = vi.fn();
  const onInspect = vi.fn();
  render(<COPanel onMessage={onMessage} onInspect={onInspect} relationships={<div>関係を表示</div>} />);
  return { onMessage, onInspect };
}

function tab(name: string) {
  fireEvent.click(screen.getByRole("button", { name }));
}

describe("Public notebook", () => {
  afterEach(() => {
    act(() => useGameStore.getState().reset());
    vi.clearAllMocks();
  });

  it("compares disagreeing reports and links the published cells, claims and quotes to their sources", () => {
    const message = makeView().public_chat[0];
    const { onInspect, onMessage } = notebook({
      day: 2,
      co_declarations: [{ player_id: "p1", day: 1, claimed_role: "seer", source_message_id: "m1" }],
      public_chat: [
        { ...message, content: "占いCO。Jiroは白" },
        { ...message, author_id: "p0", message_id: "m2", day: 2, content: "Jiroは黒" },
      ],
      public_result_claims: [
        claim,
        { ...claim, day: 2, claimant_id: "p0", source_message_id: "m2", is_werewolf: true, referenced_day: 0 },
        { ...claim, day: 2, claimant_id: "p0", source_message_id: undefined, target_id: "p1" },
        { ...claim, day: 2, claimant_id: "p2", target_id: "p3", result_type: "medium" },
      ],
    });
    const table = within(screen.getByRole("table", { name: "占い報告" }));
    expect(table.getAllByRole("columnheader")).toHaveLength(3);
    expect(table.getAllByRole("rowheader").map(h => h.textContent)).toEqual(["2日目", "1日目"]);
    expect(table.getByText("初夜")).toBeInTheDocument();
    expect(table.getAllByText("白")).toHaveLength(2);
    fireEvent.click(table.getByRole("button", { name: "Hanakoの記録" }));
    expect(onInspect).toHaveBeenCalledWith("p1");
    fireEvent.click(table.getByRole("button", { name: /Taroの占い報告、Jiroに黒/ }));
    expect(onMessage).toHaveBeenLastCalledWith("m2");
    const co = within(screen.getByRole("region", { name: "役職のCO" }));
    fireEvent.click(co.getByText(/発言へ/));
    expect(onMessage).toHaveBeenLastCalledWith("m1");
    fireEvent.click(screen.getByText("発言を比較"));
    expect(screen.getByText("占いCO。Jiroは白")).toBeVisible();
    expect(screen.getByText("Jiroは黒")).toBeVisible();
    const split = within(screen.getByLabelText("Jiroの判定割れ"));
    fireEvent.click(split.getByRole("button", { name: /Taroの占い報告、Jiroに黒/ }));
    expect(onMessage).toHaveBeenLastCalledWith("m2");
    // A report with the wrong source author may still be shown, without a link.
    const medium = within(screen.getByRole("table", { name: "霊媒報告" }));
    expect(medium.getByText("Saburo")).toBeInTheDocument();
    expect(medium.queryByRole("button", { name: /発言へ/ })).toBeNull();
    tab("相関図");
    expect(screen.getByText("関係を表示")).toBeInTheDocument();
  });

  it("filters living players by CO and a specific seer's public reports only", () => {
    notebook({
      co_declarations: [
        { player_id: "p1", day: 1, claimed_role: "seer" },
        { player_id: "p2", day: 1, claimed_role: "seer" },
      ],
      your_divine_results: [{ day: 0, seer_id: "p0", target_id: "p1", is_werewolf: true }],
      public_result_claims: [claim],
    });
    const roster = within(screen.getByRole("region", { name: "未占いの生存者" }));
    const names = () => roster.queryAllByRole("button").map(b => b.textContent);
    expect(names()).toEqual(["Taro", "Hanako"]);
    fireEvent.change(roster.getByLabelText("占い報告の範囲"), { target: { value: "p2" } });
    expect(names()).toEqual(["Taro", "Hanako", "Jiro"]);
    fireEvent.change(roster.getByLabelText("COで絞り込む"), { target: { value: "claimed" } });
    expect(names()).toEqual(["Hanako", "Jiro"]);
    fireEvent.change(roster.getByLabelText("COで絞り込む"), { target: { value: "none" } });
    expect(names()).toEqual(["Taro"]);
  });

  it("groups overnight deaths by discovery, masks private causes, and distinguishes unresolved execution", () => {
    notebook({
      phase: "dawn", day: 2,
      players: [
        { player_id: "p1", name: "Hanako", alive: false, death_day: 0, death_cause: "first_victim" },
        { player_id: "p2", name: "Jiro", alive: false, death_day: 1, death_cause: "executed" },
        { player_id: "p3", name: "Saburo", alive: false, death_day: 2, death_cause: "attacked" },
        { player_id: "p4", name: "Shiro", alive: false, death_day: 2, death_cause: "cursed" },
      ],
    });
    tab("死亡履歴");
    const deaths = screen.getByRole("table", { name: "死亡履歴" });
    const rows = within(deaths).getAllByRole("row");
    expect(rows[1]).toHaveTextContent("3日目SaburoShiro投票前");
    expect(rows[2]).toHaveTextContent("2日目犠牲者なし処刑なし");
    expect(rows[3]).toHaveTextContent("1日目Hanako初日犠牲者Jiro");
    expect(deaths).not.toHaveTextContent(/襲撃|呪殺|attacked|cursed/);
  });

  it("compares each consecutive ballot, including a switch back to the original candidate", () => {
    const { onMessage } = notebook({
      day: 2,
      vote_history: [
        { day: 1, round: 1, voter_id: "p0", target_id: "p3" },
        ...["p1", "p2", "p1"].flatMap((target_id, i) => [
          { day: 2, round: i + 1, voter_id: "p0", target_id },
          { day: 2, round: i + 1, voter_id: "p2", target_id: "p1" },
        ]),
      ],
    });
    tab("投票履歴");
    const votes = within(screen.getByRole("table", { name: "投票先の推移" }));
    expect(screen.getAllByText("2票")).toHaveLength(2);
    expect(votes.getAllByRole("rowheader")).toHaveLength(1);
    expect(votes.getByRole("rowheader")).toHaveTextContent("Taro");
    expect(votes.getAllByLabelText("変更")).toHaveLength(2);
    tab("全員を見る");
    expect(votes.getAllByRole("rowheader")).toHaveLength(2);
    fireEvent.change(screen.getByLabelText("投票日"), { target: { value: "1" } });
    expect(votes.getByRole("cell")).toHaveTextContent("Saburo");
    tab("1日目の発言を読む ↗");
    expect(onMessage).toHaveBeenCalledWith("m1");
  });

  it("confirms the user's public CO or report retraction before sending anything", async () => {
    notebook({
      mock_mode: "history",
      co_declarations: [{ day: 1, player_id: "p0", claimed_role: "seer" }],
      public_result_claims: [{ ...claim, claimant_id: "p0" }],
    });
    tab("自分のCOを撤回");
    expect(screen.getByText(/判定もすべて撤回/)).toBeVisible();
    tab("戻る");
    tab("Jiroの判定を撤回");
    expect(sendChat).not.toHaveBeenCalled();
    tab("撤回を発言");
    await waitFor(() => expect(screen.queryByText("撤回を発言")).toBeNull());
    expect(sendChat).toHaveBeenCalledWith("s1", "Jiroの判定を撤回します。");
  });
});
