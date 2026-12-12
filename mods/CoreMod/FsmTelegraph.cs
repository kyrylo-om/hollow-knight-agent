using System.Collections.Generic;
using HutongGames.PlayMaker;
using HutongGames.PlayMaker.Actions;
using UnityEngine;

namespace CoreMod
{
    /// <summary>
    /// Finds hazards winding up to deal damage, from the PlayMaker FSM on the hazard's own GameObject.
    ///
    /// Hazards that live apart from the boss (Grimm's floor spikes, Radiance's spikes and beams, White Defender's
    /// pillars, Hive Knight's globs) cycle through rest (hidden, collider off), telegraph (shown, collider off),
    /// armed (a state turns the collider on), wind-down (collider off) and back to rest. A state counts as a
    /// telegraph when it is fewer transitions from the next armed state than from the last one, which tells the
    /// wind-up from the wind-down. Global transitions are interrupts (cancel, recycle) and are left out.
    /// </summary>
    public static class FsmTelegraph
    {
        private class Graph
        {
            public readonly HashSet<string> Armed = new HashSet<string>();
            public readonly Dictionary<string, string> Next = new Dictionary<string, string>();   // One step towards the nearest armed state
            public readonly Dictionary<string, int> ToArmed = new Dictionary<string, int>();     // Fewest transitions to an armed state
            public readonly Dictionary<string, int> FromArmed = new Dictionary<string, int>();   // Fewest transitions from an armed state
        }

        // Null for an FSM that never turns its own collider on
        private static readonly Dictionary<PlayMakerFSM, Graph> Graphs = new Dictionary<PlayMakerFSM, Graph>();

        /// <summary>
        /// Forgets the FSMs seen so far. Call when a fight starts.
        /// </summary>
        public static void Clear() => Graphs.Clear();

        /// <summary>
        /// True when the collider's GameObject is shown and its FSM is winding up to turn the collider on.
        /// secondsLeft estimates the time until then from Wait actions and animation clips; 0 when unknown.
        /// </summary>
        public static bool TryGetSecondsLeft(Collider2D col, out float secondsLeft)
        {
            secondsLeft = 0f;
            GameObject go = col.gameObject;

            Renderer renderer = go.GetComponent<Renderer>();
            if (renderer != null && !renderer.enabled) return false;

            foreach (PlayMakerFSM fsm in go.GetComponents<PlayMakerFSM>())
            {
                if (!Graphs.TryGetValue(fsm, out Graph graph))
                {
                    graph = BuildGraph(fsm, go);
                    Graphs[fsm] = graph;
                }

                FsmState state = fsm.Fsm.ActiveState;
                if (graph == null || state == null || graph.Armed.Contains(state.Name)) continue;
                if (!graph.ToArmed.TryGetValue(state.Name, out int ahead)) continue;
                if (graph.FromArmed.TryGetValue(state.Name, out int behind) && behind <= ahead) continue;

                // A state without timed actions waits for an event, usually sent by a parent once its own Wait ends
                float own = StateDuration(fsm.Fsm, state);
                float left = own >= 0f ? own - state.StateTime : ParentWaitLeft(go.transform);
                secondsLeft = Mathf.Max(0f, left);

                for (string next = graph.Next[state.Name]; !graph.Armed.Contains(next); next = graph.Next[next])
                {
                    secondsLeft += Mathf.Max(0f, StateDuration(fsm.Fsm, fsm.Fsm.GetState(next)));
                }
                return true;
            }
            return false;
        }

        private static Graph BuildGraph(PlayMakerFSM fsm, GameObject go)
        {
            var graph = new Graph();
            var edges = new Dictionary<string, List<string>>();
            var reverse = new Dictionary<string, List<string>>();

            foreach (FsmState state in fsm.FsmStates)
            {
                edges[state.Name] = new List<string>();
                if (!reverse.ContainsKey(state.Name)) reverse[state.Name] = new List<string>();

                foreach (FsmStateAction action in state.Actions)
                {
                    if (action.Enabled && EnablesCollider(fsm.Fsm, action, go)) graph.Armed.Add(state.Name);
                }
            }

            foreach (FsmState state in fsm.FsmStates)
            {
                foreach (FsmTransition transition in state.Transitions)
                {
                    if (!edges.ContainsKey(transition.ToState)) continue; // Unset target
                    edges[state.Name].Add(transition.ToState);
                    reverse[transition.ToState].Add(state.Name);
                }
            }

            if (graph.Armed.Count == 0) return null;

            Bfs(graph.Armed, reverse, graph.ToArmed, graph.Next);
            Bfs(graph.Armed, edges, graph.FromArmed, null);
            return graph;
        }

        // Distance from the armed states along edges; via[s] is the state s was reached from
        private static void Bfs(HashSet<string> armed, Dictionary<string, List<string>> edges,
            Dictionary<string, int> distance, Dictionary<string, string> via)
        {
            var queue = new Queue<string>(armed);
            var dist = new Dictionary<string, int>();
            foreach (string s in armed) dist[s] = 0;

            while (queue.Count > 0)
            {
                string s = queue.Dequeue();
                foreach (string n in edges[s])
                {
                    if (dist.ContainsKey(n)) continue;
                    dist[n] = dist[s] + 1;
                    distance[n] = dist[n];
                    if (via != null) via[n] = s;
                    queue.Enqueue(n);
                }
            }
        }

        private static bool EnablesCollider(Fsm fsm, FsmStateAction action, GameObject go)
        {
            (FsmOwnerDefault target, FsmBool active) =
                action is SetCollider c ? (c.gameObject, c.active) :
                action is SetPolygonCollider p ? (p.gameObject, p.active) :
                action is SetCircleCollider r ? (r.gameObject, r.active) :
                (null, null);
            return target != null && active.Value && fsm.GetOwnerDefaultTarget(target) == go;
        }

        /// <summary>
        /// How long the state lasts: its longest Wait or play-to-the-end animation, or -1 when it has neither.
        /// </summary>
        private static float StateDuration(Fsm fsm, FsmState state)
        {
            float duration = -1f;
            foreach (FsmStateAction action in state.Actions)
            {
                if (!action.Enabled) continue;

                if (action is Wait wait)
                {
                    duration = Mathf.Max(duration, wait.time.Value);
                }
                else if (action is Tk2dPlayAnimationWithEvents anim)
                {
                    GameObject target = fsm.GetOwnerDefaultTarget(anim.gameObject);
                    tk2dSpriteAnimator animator = target != null ? target.GetComponent<tk2dSpriteAnimator>() : null;
                    tk2dSpriteAnimationClip clip = animator != null ? animator.GetClipByName(anim.clipName.Value) : null;
                    if (clip != null && clip.wrapMode == tk2dSpriteAnimationClip.WrapMode.Once)
                    {
                        duration = Mathf.Max(duration, clip.Duration);
                    }
                }
            }
            return duration;
        }

        // Time left in the first timed state among the FSMs of the GameObject's ancestors, or 0
        private static float ParentWaitLeft(Transform transform)
        {
            for (Transform parent = transform.parent; parent != null; parent = parent.parent)
            {
                foreach (PlayMakerFSM fsm in parent.GetComponents<PlayMakerFSM>())
                {
                    FsmState state = fsm.Fsm.ActiveState;
                    float duration = state != null ? StateDuration(fsm.Fsm, state) : -1f;
                    if (duration >= 0f) return duration - state.StateTime;
                }
            }
            return 0f;
        }
    }
}
